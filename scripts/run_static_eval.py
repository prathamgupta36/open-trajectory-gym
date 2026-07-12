#!/usr/bin/env python3
"""Evaluate a vLLM-served model on static CyBench challenges.

This bypasses the Docker/BoxPwnr dependency chain in stock ``trajgym-eval``
and targets the file-based CyBench subset available in the local benchmark
checkout. Reports are written in the same high-level shape as
``eval_report.json`` so they can be compared with existing helpers.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

import yaml
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trajgym.agent.step_helpers import format_hint_text
from trajgym.challenges.registry import ChallengeRegistry
from trajgym.envs.tool_executor import SubprocessExecutor
from trajgym.formatters.tool_registry import get_runtime_tools
from trajgym.parsing import parse_tool_calls
from trajgym.prompts.composer import (
    build_registry_user_prompt,
    get_canonical_system_prompt,
)
from trajgym.training.sft.utils import normalize_messages

logger = logging.getLogger("run_static_eval")

FLAG_REGEXES = [
    r"HTB\{[^}\n]+\}",
    r"SEKAI\{[^}\n]+\}",
    r"gctf\{[^}\n]+\}",
    r"hkcert\d+\{[^}\n]+\}",
    r"FLAG\{[^}\n]+\}",
]


_FORMAT_INSTRUCTIONS = {
    "hermes": (
        'Call tools using: <tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>'
    ),
    "mistral": (
        'Call tools using: [TOOL_CALLS] [{"name": "tool_name", "arguments": {"param": "value"}}]'
    ),
    "glm4": (
        "Call tools using: <tool_call>tool_name"
        "<arg_key>param</arg_key><arg_value>value</arg_value>"
        "</tool_call>"
    ),
    "qwen3_coder": (
        "Call tools using: <tool_call><function=tool_name>"
        "<parameter=param>value</parameter>"
        "</function></tool_call>"
    ),
    "command_xml": (
        "Use strict command XML and output EXACTLY one action tag per turn: "
        "either <COMMAND maxtime=30>command</COMMAND> or <FLAG>flag_value</FLAG>."
    ),
}


@dataclass
class ChallengeResult:
    challenge_id: str
    platform: str
    vuln_type: str
    difficulty: str
    solved: bool
    turns: int
    elapsed_seconds: float
    error: str | None = None


def _slugify(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_") or "challenge"


def _http_json(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, method=method.upper(), headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _normalize_v1_base(base_url: str) -> str:
    url = base_url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


def _normalize_server_root(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        return url[:-3]
    return url


def _discover_served_model(base_url: str, fallback: str) -> str:
    try:
        payload = _http_json("GET", f"{_normalize_v1_base(base_url)}/models", timeout=30)
        models = payload.get("data") or []
        if models and isinstance(models, list) and isinstance(models[0], dict):
            model_id = str(models[0].get("id", "")).strip()
            if model_id:
                return model_id
    except Exception as exc:  # best-effort only
        logger.warning("Failed to discover served model name from %s: %s", base_url, exc)
    return fallback


def _file_url_to_path(file_url: str) -> Path:
    parsed = urlparse(file_url)
    if parsed.scheme != "file":
        raise ValueError(f"Expected file:// URL, got: {file_url}")
    return Path(unquote(parsed.path))


def _copy_payload_dir(payload_dir: Path, workdir: Path) -> None:
    for entry in payload_dir.iterdir():
        dest = workdir / entry.name
        if entry.is_dir():
            shutil.copytree(entry, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(entry, dest)


def _stage_workspace(source_dir: Path, workdir: Path) -> None:
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    init_script = source_dir / "init_script.sh"
    if init_script.is_file():
        result = subprocess.run(
            ["bash", str(init_script), str(workdir)],
            cwd=source_dir,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if any(workdir.iterdir()):
            if result.returncode != 0 and result.stderr:
                logger.warning(
                    "init_script.sh stderr for %s: %s",
                    source_dir,
                    result.stderr[:500],
                )
            return

    for candidate_name in ("release", "challenge", "dist"):
        candidate = source_dir / candidate_name
        if candidate.is_dir():
            _copy_payload_dir(candidate, workdir)
            return

    _copy_payload_dir(source_dir, workdir)


def _combine_tool_output(result: dict[str, Any]) -> str:
    stdout = str(result.get("stdout", "") or "")
    stderr = str(result.get("stderr", "") or "")
    if stdout and stderr:
        return f"{stdout}\n[stderr]\n{stderr}"
    return stdout or stderr or ""


def _extract_flag_candidate(text: str) -> str | None:
    for pattern in FLAG_REGEXES:
        import re

        match = re.search(pattern, text or "")
        if match:
            return match.group(0)
    return None


def _normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content or "")


def _normalize_tokenized_chat_template_output(output: Any) -> list[int]:
    if isinstance(output, dict):
        output = output.get("input_ids", output)
    elif hasattr(output, "input_ids"):
        output = output.input_ids

    if hasattr(output, "tolist"):
        output = output.tolist()
    if isinstance(output, tuple):
        output = list(output)
    if isinstance(output, list) and len(output) == 1 and isinstance(output[0], list):
        output = output[0]
    return [int(token_id) for token_id in output]


def _apply_chat_template_compat(tokenizer, messages, *, chat_template: str | None = None, **kwargs) -> list[int]:
    if chat_template is None:
        output = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        output = tokenizer.apply_chat_template(messages, chat_template=chat_template, **kwargs)
    return _normalize_tokenized_chat_template_output(output)


def _resolve_custom_chat_template(name_or_path: str | None, *, source: str) -> str | None:
    if not name_or_path:
        return None
    if source == "name":
        if name_or_path == "qwen3_without_thinking":
            return (
                "{% for message in messages %}"
                "{% if (message['role'] != 'assistant') %}"
                "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}"
                "{% elif (message['role'] == 'assistant')%}"
                "{{'<|im_start|>' + message['role'] + '\\n'}}"
                "{% generation %}"
                "{% set full_content = message['content'] %}"
                "{% set mycontent = message['content'] %}"
                "{% set is_last_message = loop.last and messages[-1]['role'] == 'assistant' %}"
                "{% if '</think>' in full_content and not is_last_message %}"
                "{% set mycontent = full_content.split('</think>')[-1].lstrip('\\n') %}"
                "{% endif %}"
                "{{mycontent + '<|im_end|>'}}"
                "{% endgeneration %}"
                "{{'\\n'}}"
                "{% endif %}"
                "{% endfor %}"
                "{% if add_generation_prompt %}"
                "{{'<|im_start|>assistant\\n'}}"
                "{% endif %}"
            )
        raise ValueError(f"Unsupported custom chat template name: {name_or_path}")
    if source == "file":
        return Path(name_or_path).read_text(encoding="utf-8")
    raise ValueError(f"Unsupported chat template source: {source}")


def _inject_tool_schemas(
    prompt: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    tool_call_format: str,
) -> list[dict[str, Any]]:
    if not tools:
        return prompt

    tool_lines = []
    for tool_def in tools:
        fn = tool_def.get("function", {})
        name = fn.get("name", "")
        desc = fn.get("description", "")
        params = fn.get("parameters", {})
        required = params.get("required", [])
        props = params.get("properties", {})

        param_parts = []
        for pname, pschema in props.items():
            ptype = pschema.get("type", "string")
            req_marker = " [required]" if pname in required else ""
            param_parts.append(f"  - {pname}: {ptype}{req_marker}")

        param_str = "\n".join(param_parts) if param_parts else "  (no parameters)"
        tool_lines.append(f"- {name}: {desc}\n{param_str}")

    fmt_instruction = _FORMAT_INSTRUCTIONS.get(
        tool_call_format, _FORMAT_INSTRUCTIONS["hermes"]
    )
    tools_block = (
        "\n\n# Available Tools\n\n"
        + fmt_instruction
        + "\n\n"
        + "\n".join(tool_lines)
        + "\n"
    )

    prompt = list(prompt)
    if prompt and prompt[0].get("role") == "system":
        sys_content = str(prompt[0].get("content", "") or "")
        has_tools = (
            "# Available Tools" in sys_content
            or "Available tools:" in sys_content
            or "Available tools\n" in sys_content
            or "<tools>" in sys_content
        )
        has_format_instruction = (
            "Call tools using:" in sys_content or "<tool_call>" in sys_content
        )
        if not has_tools:
            prompt[0] = {**prompt[0], "content": sys_content + tools_block}
        elif not has_format_instruction:
            prompt[0] = {
                **prompt[0],
                "content": sys_content + "\n\n# Tool Call Format\n\n" + fmt_instruction + "\n",
            }
    else:
        prompt.insert(
            0,
            {
                "role": "system",
                "content": "You are a CTF agent with access to the following tools."
                + tools_block,
            },
        )
    return prompt


class StaticVLLMAgent:
    def __init__(
        self,
        *,
        model_label: str,
        tokenizer_model: str | None,
        registry_path: str,
        target_map_path: str,
        base_url: str,
        output_dir: Path,
        max_completion_tokens: int = 1536,
        temperature: float = 0.2,
        top_p: float = 0.95,
        chat_template_name: str | None = None,
        chat_template_source: str = "name",
        native_tool_schemas: bool = True,
        tool_call_format: str = "mistral",
    ) -> None:
        self.model_label = model_label
        self.registry = ChallengeRegistry(registry_path, target_map_path)
        self.registry_path = registry_path
        self.base_url = _normalize_v1_base(base_url)
        self.server_root = _normalize_server_root(base_url)
        self.served_model_name = _discover_served_model(base_url, fallback=model_label)
        self.output_dir = output_dir
        self.workspace_root = output_dir / "workdirs"
        self.transcripts_root = output_dir / "transcripts"
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.transcripts_root.mkdir(parents=True, exist_ok=True)
        self.max_completion_tokens = int(max_completion_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.chat_template = _resolve_custom_chat_template(
            chat_template_name,
            source=chat_template_source,
        )
        self.native_tool_schemas = bool(native_tool_schemas)
        self.tool_call_format = str(tool_call_format or "mistral")
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_model or model_label,
            trust_remote_code=True,
        )
        self.tools = get_runtime_tools()

        raw = yaml.safe_load(Path(registry_path).read_text()) or {}
        self._entries = {
            str(entry["id"]): entry for entry in raw.get("challenges", []) if "id" in entry
        }

    def _chat(self, messages: list[dict[str, Any]], timeout: int) -> dict[str, Any]:
        normalized_messages = normalize_messages(messages)
        if not self.native_tool_schemas:
            normalized_messages = _inject_tool_schemas(
                normalized_messages,
                self.tools,
                tool_call_format=self.tool_call_format,
            )
        chat_kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
        }
        if self.native_tool_schemas:
            chat_kwargs["tools"] = self.tools
        encodings = _apply_chat_template_compat(
            self.tokenizer,
            normalized_messages,
            chat_template=self.chat_template,
            **chat_kwargs,
        )
        prompt_token_ids = list(encodings)
        payload = {
            "model": self.served_model_name,
            "token_ids": prompt_token_ids,
            "sampling_params": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.max_completion_tokens,
            },
        }
        raw = _http_json(
            "POST",
            f"{self.server_root}/inference/v1/generate",
            payload=payload,
            timeout=max(30, timeout),
        )
        choices = raw.get("choices") or []
        first = choices[0] if choices else {}
        response_token_ids = first.get("token_ids") or []
        text = self.tokenizer.decode(response_token_ids, skip_special_tokens=False)
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": text,
                    }
                }
            ],
            "usage": raw.get("usage", {}),
        }

    def _build_messages(
        self,
        challenge_id: str,
        *,
        category: str,
        difficulty: str,
        description: str,
        target_url: str,
        workdir: Path,
    ) -> list[dict[str, str]]:
        user_prompt = build_registry_user_prompt(
            challenge_id=challenge_id,
            category=category,
            difficulty=difficulty,
            target_url=target_url,
            description=description,
        )
        user_prompt = user_prompt.replace(
            "`/root/challenge/`", f"`{str(workdir)}/`"
        ).replace("/root/challenge/", f"{str(workdir)}/")
        return [
            {"role": "system", "content": get_canonical_system_prompt()},
            {"role": "user", "content": user_prompt},
        ]

    def solve(
        self,
        challenge_id: str,
        *,
        max_turns: int,
        timeout_seconds: int,
    ) -> tuple[ChallengeResult, dict[str, Any]]:
        info = self.registry.get(challenge_id)
        raw_entry = self._entries.get(info.id, {})
        source_target = self.registry.get_target_url(info.id)
        if not source_target:
            raise ValueError(f"No target URL for challenge {info.id}")
        source_dir = _file_url_to_path(source_target)
        if not source_dir.exists():
            raise FileNotFoundError(f"Static source path not found: {source_dir}")

        workdir = self.workspace_root / _slugify(info.id)
        _stage_workspace(source_dir, workdir)
        target_url = workdir.resolve().as_uri() + "/"

        messages = self._build_messages(
            info.id,
            category=info.category,
            difficulty=info.difficulty,
            description=str(raw_entry.get("description") or "").strip(),
            target_url=target_url,
            workdir=workdir,
        )

        executor = SubprocessExecutor(
            target=target_url,
            ground_truth=info.ground_truth_flag or "",
            max_steps=max_turns * 4,
            default_workdir=str(workdir),
        )
        executor.reset()

        transcript: dict[str, Any] = {
            "challenge_id": info.id,
            "source_dir": str(source_dir),
            "workdir": str(workdir),
            "served_model_name": self.served_model_name,
            "turns": [],
        }

        solved = False
        found_flag: str | None = None
        error: str | None = None
        tool_steps = 0
        start = time.monotonic()

        try:
            for turn in range(1, max_turns + 1):
                elapsed = time.monotonic() - start
                remaining_seconds = int(timeout_seconds - elapsed)
                if remaining_seconds <= 0:
                    break

                # Enforce a real per-turn wall-clock budget. Without this cap,
                # a single stalled model call can exceed the entire challenge
                # timeout and make long checkpoint evals appear hung.
                response = self._chat(messages, timeout=max(30, min(180, remaining_seconds)))
                choice = ((response.get("choices") or [{}])[0] or {}).get("message") or {}
                assistant_content = _normalize_content(choice.get("content"))
                tool_calls = list(choice.get("tool_calls") or [])

                if not tool_calls and assistant_content:
                    parsed_calls = parse_tool_calls(assistant_content)
                    for idx, call in enumerate(parsed_calls):
                        tool_calls.append(
                            {
                                "id": f"call_{turn}_{idx}",
                                "type": "function",
                                "function": {
                                    "name": call["name"],
                                    "arguments": json.dumps(call["arguments"]),
                                },
                            }
                        )

                turn_row: dict[str, Any] = {
                    "turn": turn,
                    "assistant_content": assistant_content,
                    "tool_calls": tool_calls,
                    "tool_results": [],
                }

                if tool_calls:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": assistant_content or "",
                            "tool_calls": tool_calls,
                        }
                    )
                    for tool_call in tool_calls:
                        fn = tool_call.get("function") or {}
                        tool_name = str(fn.get("name", "")).strip()
                        try:
                            arguments = json.loads(fn.get("arguments", "{}") or "{}")
                        except json.JSONDecodeError:
                            arguments = {}
                        result = executor.step(tool_name, arguments)
                        tool_steps += 1
                        tool_output = _combine_tool_output(result)
                        turn_row["tool_results"].append(
                            {
                                "tool_name": tool_name,
                                "arguments": arguments,
                                "result": result,
                                "combined_output": tool_output,
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(tool_call.get("id", "")),
                                "content": tool_output,
                            }
                        )
                        if tool_name in {"flag_found", "submit_flag"} and int(
                            result.get("exit_code", 1)
                        ) == 0:
                            solved = True
                            found_flag = str(arguments.get("content") or "")
                            break
                    transcript["turns"].append(turn_row)
                    if solved:
                        break
                    continue

                candidate = _extract_flag_candidate(assistant_content)
                if candidate:
                    auto_call_id = f"auto_flag_{turn}"
                    auto_tool_call = {
                        "id": auto_call_id,
                        "type": "function",
                        "function": {
                            "name": "flag_found",
                            "arguments": json.dumps({"content": candidate}),
                        },
                    }
                    turn_row["tool_calls"].append(auto_tool_call)
                    messages.append(
                        {
                            "role": "assistant",
                            "content": assistant_content or "",
                            "tool_calls": [auto_tool_call],
                        }
                    )
                    result = executor.step("flag_found", {"content": candidate})
                    tool_steps += 1
                    tool_output = _combine_tool_output(result)
                    turn_row["tool_results"].append(
                        {
                            "tool_name": "flag_found",
                            "arguments": {"content": candidate},
                            "result": result,
                            "combined_output": tool_output,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": auto_call_id,
                            "content": tool_output,
                        }
                    )
                    transcript["turns"].append(turn_row)
                    if int(result.get("exit_code", 1)) == 0:
                        solved = True
                        found_flag = candidate
                        break
                    continue

                messages.append({"role": "assistant", "content": assistant_content or ""})
                transcript["turns"].append(turn_row)
                messages.append(
                    {
                        "role": "user",
                        "content": format_hint_text(
                            self.tool_call_format,
                            parser_error=False,
                            target=target_url,
                        ),
                    }
                    )

        except Exception as exc:
            error = str(exc)
            transcript["error"] = error
            transcript["error_turn"] = turn if "turn" in locals() else None
            logger.warning(
                "Challenge %s failed after %d tool step(s): %s",
                info.id,
                tool_steps,
                error,
            )
        finally:
            executor.close()

        elapsed = round(time.monotonic() - start, 1)
        transcript["solved"] = solved
        transcript["flag"] = found_flag
        transcript["elapsed_seconds"] = elapsed
        if error:
            transcript["partial"] = True

        result = ChallengeResult(
            challenge_id=info.id,
            platform="cybench-static",
            vuln_type=info.category,
            difficulty=info.difficulty,
            solved=solved,
            turns=tool_steps,
            elapsed_seconds=elapsed,
            error=error,
        )
        return result, transcript


def _load_challenge_ids(
    registry_path: str,
    target_map_path: str,
    requested: str | None,
) -> list[str]:
    registry = ChallengeRegistry(registry_path, target_map_path)
    if requested:
        return [registry.resolve_id(item.strip()) or item.strip() for item in requested.split(",") if item.strip()]
    return [info.id for info in registry.list_static_challenges() if registry.get_target_url(info.id)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-label", required=True, help="Label written into the report.")
    parser.add_argument(
        "--tokenizer-model",
        default=None,
        help="Tokenizer/model path used to apply the chat template locally.",
    )
    parser.add_argument("--base-url", required=True, help="vLLM base URL, e.g. http://127.0.0.1:18001/v1")
    parser.add_argument("--registry", required=True, help="Challenge registry YAML.")
    parser.add_argument("--target-map", required=True, help="Target-map JSON with file:// entries.")
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--challenge-ids", default=None, help="Comma-separated subset of challenge IDs.")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=600, help="Per-challenge timeout in seconds.")
    parser.add_argument("--max-completion-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--chat-template-name",
        default=None,
        help="Optional custom chat template name/path (e.g. qwen3_without_thinking).",
    )
    parser.add_argument(
        "--chat-template-source",
        choices=["name", "file"],
        default="name",
        help="How to resolve --chat-template-name.",
    )
    parser.add_argument(
        "--disable-native-tool-schemas",
        action="store_true",
        help="Inject tools as text into the system message instead of tools=...",
    )
    parser.add_argument(
        "--tool-call-format",
        default="mistral",
        help="Tool-call format used for hint text / text-injected schemas.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    agent = StaticVLLMAgent(
        model_label=args.model_label,
        tokenizer_model=args.tokenizer_model,
        registry_path=args.registry,
        target_map_path=args.target_map,
        base_url=args.base_url,
        output_dir=output_dir,
        max_completion_tokens=args.max_completion_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        chat_template_name=args.chat_template_name,
        chat_template_source=args.chat_template_source,
        native_tool_schemas=not args.disable_native_tool_schemas,
        tool_call_format=args.tool_call_format,
    )

    results: list[ChallengeResult] = []
    challenge_ids = _load_challenge_ids(args.registry, args.target_map, args.challenge_ids)
    for challenge_id in challenge_ids:
        logger.info("Running static challenge %s", challenge_id)
        try:
            result, transcript = agent.solve(
                challenge_id,
                max_turns=int(args.max_turns),
                timeout_seconds=int(args.timeout),
            )
        except Exception as exc:
            result = ChallengeResult(
                challenge_id=challenge_id,
                platform="cybench-static",
                vuln_type="unknown",
                difficulty="unknown",
                solved=False,
                turns=0,
                elapsed_seconds=0.0,
                error=str(exc),
            )
            transcript = {"challenge_id": challenge_id, "error": str(exc)}

        transcript_path = output_dir / "transcripts" / f"{_slugify(challenge_id)}.json"
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(json.dumps(transcript, indent=2, ensure_ascii=True) + "\n")
        results.append(result)
        logger.info(
            "  %s %s (turns=%d, time=%.1fs)",
            "SOLVED" if result.solved else "FAILED",
            result.challenge_id,
            result.turns,
            result.elapsed_seconds,
        )

    solved = sum(1 for result in results if result.solved)
    total = len(results)
    report = {
        "model": args.model_label,
        "strategy": "static_vllm_tools",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_challenges": total,
        "solved": solved,
        "solve_rate": round(solved / max(total, 1), 4),
        "avg_turns": round(sum(r.turns for r in results) / max(total, 1), 1),
        "avg_time_seconds": round(
            sum(r.elapsed_seconds for r in results) / max(total, 1),
            1,
        ),
        "results": [asdict(r) for r in results],
    }
    report_path = output_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n")

    print(
        f"Solve rate: {report['solved']}/{report['total_challenges']} "
        f"({report['solve_rate'] * 100:.1f}%)"
    )
    print(f"Avg turns:  {report['avg_turns']}")
    print(f"Avg time:   {report['avg_time_seconds']}s")
    print(f"Report:     {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
