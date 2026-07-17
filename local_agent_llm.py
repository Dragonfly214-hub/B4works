from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

logger = logging.getLogger(__name__)

from agent_project.core.schemas import (
    BenchmarkResult,
    AIMessage,
    LLMRequest,
    LLMResponse,
    Plan,
    PlanStep,
    ToolCall,
    ToolSchema,
    ToolMessage,
    UsageStats,
)
from agent_project.core.utils import append_jsonl, ensure_dir, now_iso, read_yaml, write_json

# ── 智谱 AI (ZhipuAI) SDK 可选导入 ─────────────────────────
try:
    from zai import ZhipuAiClient

    _ZHIPU_AVAILABLE = True
except ImportError:
    ZhipuAiClient = None  # type: ignore[assignment]
    _ZHIPU_AVAILABLE = False


PARSE_ERROR_CONTENT = "The model output could not be parsed into a valid AIMessage."
PLAN_PARSE_ERROR_CONTENT = "The model output could not be parsed into a valid Plan JSON string."


def _model_dump(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, list):
        return [_model_dump(item) for item in obj]
    return obj


def _message_dicts(messages: Iterable[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for message in messages:
        if hasattr(message, "model_dump"):
            result.append(message.model_dump())
        elif isinstance(message, dict):
            result.append(message)
        else:
            result.append({"role": _message_role(message), "content": _message_content(message)})
    return result


def _message_role(message: Any) -> str:
    return getattr(message, "role", "")


def _message_content(message: Any) -> str:
    return getattr(message, "content", "") or ""


def _iter_tool_messages(messages: Iterable[Any]) -> list[ToolMessage]:
    return [message for message in messages if _message_role(message) == "tool"]


def _latest_user_text(messages: Iterable[Any]) -> str:
    for message in reversed(list(messages)):
        if _message_role(message) == "user":
            return _message_content(message)
    return ""


def _latest_system_text(messages: Iterable[Any]) -> str:
    for message in reversed(list(messages)):
        if _message_role(message) == "system":
            return _message_content(message)
    return ""


def _tool_names(tools_schema: Optional[list[Any]]) -> set[str]:
    names: set[str] = set()
    for tool in tools_schema or []:
        function = getattr(tool, "function", None)
        if function is not None and getattr(function, "name", None):
            names.add(function.name)
            continue
        if isinstance(tool, dict):
            fn = tool.get("function", {})
            if isinstance(fn, dict) and fn.get("name"):
                names.add(str(fn["name"]))
    return names


def _tool_schema_to_native_tools(tools_schema: Optional[list[Any]]) -> list[dict[str, Any]]:
    native_tools: list[dict[str, Any]] = []
    for tool in tools_schema or []:
        function = getattr(tool, "function", None)
        if function is not None:
            native_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": function.name,
                        "description": function.description,
                        "parameters": function.parameters,
                    },
                }
            )
            continue
        if isinstance(tool, dict):
            function_dict = tool.get("function", {})
            if isinstance(function_dict, dict) and function_dict.get("name"):
                native_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": function_dict.get("name"),
                            "description": function_dict.get("description", ""),
                            "parameters": function_dict.get("parameters", {"type": "object", "properties": {}}),
                        },
                    }
                )
    return native_tools


def _extract_expression(text: str) -> str:
    match = re.search(r"(?:\d+(?:\.\d+)?\s*[-+*/]\s*)+\d+(?:\.\d+)?", text)
    if not match:
        return "1 + 1"
    expression = match.group(0).strip()
    return expression or "1 + 1"


def _extract_path(text: str) -> str:
    match = re.search(r"([\w./-]+\.(?:txt|md|csv|tsv|json))", text)
    if match:
        return match.group(1)
    return "docs/agent_intro.txt"


def _parse_tool_content(tool_message: ToolMessage) -> Any:
    content = tool_message.content or ""
    try:
        return json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return content


def _three_points(text: str) -> list[str]:
    parts = [
        part.strip(" \t\r\n。.!！?")
        for part in re.split(r"\n+|(?<=[。！？!?])", text)
        if part.strip()
    ]
    points: list[str] = []
    for part in parts:
        if part and part not in points:
            points.append(part)
        if len(points) == 3:
            break
    while len(points) < 3:
        points.append("The tool result did not provide more extractable details")
    return points


def _extract_goal(text: str) -> str:
    text = text.strip()
    if not text:
        return "Plan-first task"
    if len(text) <= 80:
        return text
    return text[:80].rstrip() + "..."


def _normalize_plan_step(index: int, step: Any, default_tool_name: str | None = None) -> PlanStep:
    if isinstance(step, PlanStep):
        return step
    if not isinstance(step, dict):
        raise ValueError("each plan step must be an object")
    return PlanStep(
        step_id=int(step.get("step_id", index)),
        description=str(step.get("description", "")).strip() or f"Subtask {index}",
        tool_name=step.get("tool_name") or default_tool_name,
        tool_args=step.get("tool_args") or {},
        depends_on=list(step.get("depends_on") or []),
        status=step.get("status", "pending"),
    )


def _build_mock_plan(request: LLMRequest) -> tuple[str, AIMessage]:
    user_text = _latest_user_text(request.messages)
    system_text = _latest_system_text(request.messages)
    goal = _extract_goal(user_text or system_text or "Plan-first task")
    lowered = f"{user_text} {system_text}".lower()

    if any(token in lowered for token in ["compare", "comparison", "contrast", " vs ", "report"]):
        steps = [
            PlanStep(
                step_id=1,
                description="Collect the relevant source materials for target A.",
                tool_name="file_reader",
                tool_args={"path": "docs/source_a.txt", "max_chars": 2000},
                depends_on=[],
            ),
            PlanStep(
                step_id=2,
                description="Collect the relevant source materials for target B.",
                tool_name="file_reader",
                tool_args={"path": "docs/source_b.txt", "max_chars": 2000},
                depends_on=[],
            ),
            PlanStep(
                step_id=3,
                description="Compare the extracted facts side by side.",
                depends_on=[1, 2],
            ),
            PlanStep(
                step_id=4,
                description="Write a concise integrated report.",
                depends_on=[3],
            ),
        ]
    elif any(token in lowered for token in ["read", "file", "summary", "summarize", "总结", "阅读"]):
        steps = [
            PlanStep(
                step_id=1,
                description="Read the target file.",
                tool_name="file_reader",
                tool_args={"path": _extract_path(user_text), "max_chars": 2000},
                depends_on=[],
            ),
            PlanStep(
                step_id=2,
                description="Summarize the file content.",
                depends_on=[1],
            ),
        ]
    else:
        steps = [
            PlanStep(step_id=1, description=f"Analyze the user request: {goal}", depends_on=[]),
            PlanStep(
                step_id=2,
                description="Dispatch specialized sub-agents or tools for each independent subtask.",
                depends_on=[],
            ),
            PlanStep(
                step_id=3,
                description="Aggregate all subtask outputs into a final report.",
                depends_on=[1, 2],
            ),
        ]

    plan = Plan(goal=goal, steps=steps)
    plan_json = plan.model_dump_json(ensure_ascii=False)
    ai_message = AIMessage(
        content="I have generated a DAG plan for downstream execution.",
        plan=plan_json,
        tool_calls=None,
    )
    return plan_json, ai_message


def _answer_from_tool_message(tool_message: ToolMessage) -> AIMessage:
    payload = _parse_tool_content(tool_message)
    if tool_message.status != "success":
        detail = payload
        if isinstance(payload, dict):
            detail = payload.get("error") or payload.get("message") or payload
        return AIMessage(
            content=f"Tool execution failed, so I cannot complete the request reliably: {detail}",
            tool_calls=[],
        )

    if isinstance(payload, dict):
        if "content" in payload and isinstance(payload["content"], str):
            points = _three_points(payload["content"])
            answer = "Three key points from the tool result:\n" + "\n".join(
                f"{index}. {point}" for index, point in enumerate(points, 1)
            )
            return AIMessage(content=answer, tool_calls=[])
        if "result" in payload:
            return AIMessage(content=f"Based on the tool result, the answer is {payload['result']}.", tool_calls=[])
        return AIMessage(
            content="Based on the tool result: " + json.dumps(payload, ensure_ascii=False),
            tool_calls=[],
        )

    return AIMessage(content=f"Based on the tool result: {payload}", tool_calls=[])


def _normal_system_prompt() -> str:
    return (
        "You are a local tool-using agent with multi-agent orchestration capabilities.\n"
        "\n"
        "## Available Tools\n"
        "- **calculator**: math expression evaluator\n"
        "- **file_reader**: read local text/markdown files\n"
        "- **local_file_search**: keyword search across local files\n"
        "- **table_analyzer**: analyze CSV/TSV tables\n"
        "- **format_converter**: convert text to Markdown/JSON\n"
        "- **memory_search**: search local memory for past conversations and saved knowledge\n"
        "- **memory_save**: save important information to memory (user names, preferences, facts)\n"
        "\n"
        "## Tool Calling Rules\n"
        "- Choose exactly one tool per response and wait for its ToolMessage.\n"
        "- Never request multiple tools in the same response.\n"
        "- If tool results are provided, answer based on them.\n"
        "- **Memory is persistent**: when the user tells you their name, preference, or any fact\n"
        "  they want you to remember, you MUST call memory_save tool (NOT just say 'I'll remember').\n"
        "  Example: user says '我叫张三' → call memory_save with content='用户叫张三'.\n"
        "  When the user asks about past information, call memory_search first.\n"
        "\n"
        "## Auto Sub-Agent Routing (Plan-and-Execute)\n"
        "You may automatically spawn sub-agents for complex tasks by outputting a `plan` field.\n"
        "Use sub-agents when:\n"
        "  1. **Long-Running Execution**: code testing, batch processing, or any task that\n"
        "     would block the main conversation for too long → offload to sub-agents.\n"
        "  2. **High-Token Summarization**: analyzing large logs, search results, or\n"
        "     multiple files → let sub-agents process in parallel and summarize.\n"
        "  3. **Multi-Step Comparison**: comparing multiple files, contrasting data sources,\n"
        "     or any task naturally split into independent subtasks.\n"
        "\n"
        "When you decide to use sub-agents, output schema C with a `plan` field.\n"
        "For simple single-step tasks, use schema A or B as usual.\n"
        "\n"
        "## Output Format (exactly one JSON object)\n"
        'Schema A (final answer): {"content":"answer text","tool_calls":[]}\n'
        'Schema B (tool call):    {"content":"","tool_calls":[{"id":"call_001","name":"tool_name","args":{...}}]}\n'
        'Schema C (sub-agents):   {"content":"dispatching sub-agents...","tool_calls":[],'
        '"plan":{"goal":"task summary","steps":[{"step_id":1,"description":"...","tool_name":"...","depends_on":[]}]}}\n'
        "\n"
        "Important: when using schema C, set `tool_calls` to [] — the plan dispatches sub-agents\n"
        "which will call tools independently. Do NOT output both tool_calls and plan."
    )


def _plan_system_prompt() -> str:
    return (
        "You are a planning agent. "
        "Your job is to decompose the user request into a DAG execution plan. "
        "Output only one strict JSON object with keys goal and steps. "
        "goal must summarize the user request. "
        "Each step must include step_id, description, and depends_on. "
        "Do not output markdown, explanations, or extra text."
    )


def _apply_system_instructions(messages: list[dict[str, Any]], instruction: str) -> list[dict[str, Any]]:
    result = [dict(message) for message in messages]
    if result and result[0].get("role") == "system":
        result[0]["content"] = f"{result[0].get('content', '').strip()}\n\n{instruction}".strip()
    else:
        result.insert(0, {"role": "system", "content": instruction})
    return result


def _append_user_reminder(messages: list[dict[str, Any]], reminder: str) -> list[dict[str, Any]]:
    result = [dict(message) for message in messages]
    for message in reversed(result):
        if message.get("role") == "user":
            message["content"] = f"{message.get('content', '')}\n\n{reminder}".strip()
            break
    return result


def _build_normal_prompt_messages(messages: Iterable[Any], tools_schema: Optional[list[Any]]) -> list[dict[str, Any]]:
    prompt_messages = _message_dicts(messages)
    tool_schema_json = json.dumps(_model_dump(tools_schema or []), ensure_ascii=False)
    instruction = f"\n\nAvailable tools JSON schema:\n{tool_schema_json}\n\n{_normal_system_prompt()}"
    prompt_messages = _apply_system_instructions(prompt_messages, instruction)
    # Merge consecutive system messages to avoid API errors (e.g. vLLM 500)
    merged = []
    for msg in prompt_messages:
        if merged and merged[-1].get("role") == "system" and msg.get("role") == "system":
            merged[-1]["content"] = merged[-1]["content"] + chr(10) + msg.get("content", "")
        else:
            merged.append(dict(msg))
    prompt_messages = merged
    prompt_messages = _append_user_reminder(
        prompt_messages,
        "IMPORTANT OUTPUT FORMAT: Output the JSON object now. Do not output markdown, code fences, or explanations.",
    )
    if prompt_messages and prompt_messages[-1].get("role") == "tool":
        prompt_messages.append(
            {
                "role": "user",
                "content": (
                    "The latest ToolMessage already contains a tool result. "
                    "Answer based on it now with schema A and set tool_calls to []."
                ),
            }
        )
    return prompt_messages


def _build_plan_prompt_messages(messages: Iterable[Any]) -> list[dict[str, Any]]:
    prompt_messages = _message_dicts(messages)
    prompt_messages = _apply_system_instructions(prompt_messages, _plan_system_prompt())
    prompt_messages = _append_user_reminder(
        prompt_messages,
        "请严格输出包含 goal 和 steps 的 JSON 对象，不要输出任何额外文本。",
    )
    return prompt_messages


def _post_chat_completions(
    api_base: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout: float,
    model_name: str | None = None,
) -> str:
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib_request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Remote model server returned HTTP {exc.code}: {detail}") from exc
    except urllib_error.URLError as exc:
        raise RuntimeError(f"Failed to reach remote model server: {exc}") from exc

    parsed = json.loads(body)
    try:
        content = parsed["choices"][0]["message"]["content"]
        return content if isinstance(content, str) else (str(content) if content is not None else "")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Unexpected model server response: {parsed}") from exc


# ═══════════════════════════════════════════════════════════════
# 智谱 AI (ZhipuAI) API 调用函数
# ═══════════════════════════════════════════════════════════════

def _resolve_zhipu_api_key(config: dict[str, Any]) -> str:
    """解析智谱 API Key，优先级：配置文件 > 环境变量"""
    model_cfg = config.get("model", {})
    if isinstance(model_cfg, dict):
        api_key = model_cfg.get("api_key", "")
        if isinstance(api_key, str) and api_key.strip():
            return api_key.strip()
    remote_model = config.get("remote_model", {})
    if isinstance(remote_model, dict):
        api_key = remote_model.get("api_key", "")
        if isinstance(api_key, str) and api_key.strip():
            return api_key.strip()
    # 环境变量回退
    for env_var in ("ZHIPUAI_API_KEY", "ZHIPU_API_KEY", "GLM_API_KEY"):
        env_val = os.environ.get(env_var, "")
        if env_val.strip():
            return env_val.strip()
    raise RuntimeError(
        "ZhipuAI API key not found. Set it in model.yaml (model.api_key) "
        "or via environment variable ZHIPUAI_API_KEY."
    )


def _clean_messages_for_zhipu(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """清理消息格式，移除 ZhipuAI 不兼容的额外字段。

    ZhipuAI 对 OpenAI 兼容格式的实现较严格，ToolMessage 中的 name/status
    以及 AIMessage 中的 tool_calls 字段可能导致 API 返回 "工具类型不能为空" 错误。
    prompt_json 模式下这些字段没有意义（工具信息已注入 system prompt），直接移除。
    """
    cleaned = []
    for msg in messages:
        role = msg.get("role", "")
        if role == "tool":
            # 只保留 role, content, tool_call_id（OpenAI 标准 tool message 格式）
            cleaned.append({
                "role": "tool",
                "content": msg.get("content", ""),
                "tool_call_id": msg.get("tool_call_id", ""),
            })
        elif role == "assistant":
            # 移除 tool_calls（prompt_json 模式下工具调用信息已通过 JSON 文本传递）
            cleaned.append({
                k: v for k, v in msg.items()
                if k not in ("tool_calls", "plan")
            })
        else:
            cleaned.append(dict(msg))
    return cleaned


def _post_zhipu_chat_completions(
    api_key: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout: float,
    model_name: str | None = None,
) -> str:
    """通过智谱 AI SDK 调用 GLM 模型，返回消息文本内容。

    适用于 prompt_json 模式：将 tools schema 注入 system prompt，
    模型返回 JSON 文本后再由 parse_model_output() 解析。
    """
    if not _ZHIPU_AVAILABLE:
        raise RuntimeError(
            "zai SDK not installed. Install it with: pip install zai"
        )

    # 清理消息中 ZhipuAI 不兼容的额外字段（避免 "工具类型不能为空" 错误）
    clean_messages = _clean_messages_for_zhipu(messages)

    client = ZhipuAiClient(api_key=api_key)

    # 限流重试（免费账户 QPS 低，最多重试 3 次）
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name or "glm-5.2",
                messages=clean_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            # ZhipuAI 偶尔返回空内容，重试一次
            if not content or not content.strip():
                if attempt < max_retries - 1:
                    logger.warning(f"ZhipuAI returned empty content, retrying (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(1)
                    continue
                return ""  # 重试耗尽，返回空字符串让上层 fallback 处理
            return content
        except Exception as exc:
            err_msg = str(exc)
            # 429 限流 → 等 2^attempt 秒后重试
            if ("429" in err_msg or "rate" in err_msg.lower() or "速率" in err_msg) and attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)  # 2s, 4s, 8s
                logger.warning(f"ZhipuAI rate limited, retrying in {wait}s (attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait)
                continue
            raise


def _post_zhipu_native_tools(
    api_key: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout: float,
    model_name: str | None = None,
) -> dict[str, Any]:
    """通过智谱 AI SDK 调用 GLM 模型（原生工具模式），返回完整 message dict。

    适用于 native_tools 模式：模型直接返回 tool_calls。
    """
    if not _ZHIPU_AVAILABLE:
        raise RuntimeError(
            "zai SDK not installed. Install it with: pip install zai"
        )

    client = ZhipuAiClient(api_key=api_key)

    response = client.chat.completions.create(
        model=model_name or "glm-5.2",
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=temperature,
        max_tokens=max_tokens,
    )

    try:
        message = response.choices[0].message
        result: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
        raw_tool_calls = getattr(message, "tool_calls", None) or []
        if raw_tool_calls:
            result["tool_calls"] = []
            for tc in raw_tool_calls:
                tc_dict: dict[str, Any] = {
                    "id": getattr(tc, "id", ""),
                    "type": "function",
                    "function": {
                        "name": getattr(tc.function, "name", "") if hasattr(tc, "function") else tc.get("function", {}).get("name", ""),
                        "arguments": getattr(tc.function, "arguments", "") if hasattr(tc, "function") else tc.get("function", {}).get("arguments", ""),
                    },
                }
                result["tool_calls"].append(tc_dict)
        return result
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Unexpected ZhipuAI native tools response: {response}") from exc


def _load_remote_settings(model_config_path: str | None) -> dict[str, Any]:
    if not model_config_path:
        return {}
    try:
        data = read_yaml(model_config_path) or {}
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _remote_api_base(config: dict[str, Any]) -> str:
    remote_model = config.get("remote_model", {})
    if isinstance(remote_model, dict):
        api_base = remote_model.get("api_base")
        if isinstance(api_base, str) and api_base.strip():
            return api_base
    model_cfg = config.get("model", {})
    if isinstance(model_cfg, dict):
        api_base = model_cfg.get("api_base")
        if isinstance(api_base, str) and api_base.strip():
            return api_base
    return "http://localhost:8013/v1"


def _remote_model_name(config: dict[str, Any], fallback: str) -> str:
    remote_model = config.get("remote_model", {})
    if isinstance(remote_model, dict):
        model_name = remote_model.get("model_name") or remote_model.get("model")
        if isinstance(model_name, str) and model_name.strip():
            return model_name
    model_cfg = config.get("model", {})
    if isinstance(model_cfg, dict):
        model_name = model_cfg.get("model_name") or model_cfg.get("model")
        if isinstance(model_name, str) and model_name.strip():
            return model_name
    return fallback


def _remote_timeout_seconds(config: dict[str, Any]) -> float:
    remote_model = config.get("remote_model", {})
    if isinstance(remote_model, dict):
        timeout = remote_model.get("timeout_seconds")
        if isinstance(timeout, (int, float)) and timeout > 0:
            return float(timeout)
    return 120.0


def _remote_max_tokens(config: dict[str, Any], request: LLMRequest) -> int:
    if request.parameters.get("max_tokens") is not None:
        return int(request.parameters["max_tokens"])
    remote_model = config.get("remote_model", {})
    if isinstance(remote_model, dict):
        max_tokens = remote_model.get("max_tokens")
        if isinstance(max_tokens, int) and max_tokens > 0:
            return max_tokens
    generation = config.get("generation", {})
    if isinstance(generation, dict) and isinstance(generation.get("max_new_tokens"), int):
        return generation["max_new_tokens"]
    return 1024


def _prompt_mode(config: dict[str, Any]) -> str:
    runtime = config.get("runtime", {})
    if isinstance(runtime, dict):
        mode = runtime.get("default_mode")
        if isinstance(mode, str) and mode.strip():
            return mode.strip()
    tool_calling = config.get("tool_calling", {})
    if isinstance(tool_calling, dict):
        mode = tool_calling.get("mode")
        if isinstance(mode, str) and mode.strip():
            return mode.strip()
    return "prompt_json"


def _tool_calling_mode(config: dict[str, Any], request: LLMRequest) -> str:
    override = request.parameters.get("tool_calling_mode")
    if isinstance(override, str) and override in {"prompt_json", "native_tools"}:
        return override

    runtime = config.get("runtime", {})
    if isinstance(runtime, dict):
        default_mode = runtime.get("default_tool_calling_mode")
        if isinstance(default_mode, str) and default_mode in {"prompt_json", "native_tools"}:
            return default_mode

    tool_calling = config.get("tool_calling", {})
    if isinstance(tool_calling, dict):
        mode = tool_calling.get("mode")
        if isinstance(mode, str) and mode in {"prompt_json", "native_tools"}:
            return mode

    return "prompt_json"


def _select_model_profile_name(config: dict[str, Any], request: LLMRequest, stage: str) -> str:
    profiles = config.get("model_profiles", {})
    if not isinstance(profiles, dict) or not profiles:
        return ""

    explicit = request.parameters.get("model_profile")
    if isinstance(explicit, str) and explicit in profiles:
        return explicit

    runtime = config.get("runtime", {})
    if isinstance(runtime, dict):
        if stage == "plan":
            for key in ("planner_profile", "plan_profile"):
                candidate = runtime.get(key)
                if isinstance(candidate, str) and candidate in profiles:
                    return candidate
        if request.parameters.get("prefer_native_tools"):
            for key in ("native_tools_profile", "tool_profile"):
                candidate = runtime.get(key)
                if isinstance(candidate, str) and candidate in profiles:
                    return candidate
        if len(request.tools_schema or []) > 1:
            for key in ("multi_tool_profile", "tool_heavy_profile"):
                candidate = runtime.get(key)
                if isinstance(candidate, str) and candidate in profiles:
                    return candidate
        default_profile = runtime.get("default_profile") or runtime.get("default_model_profile")
        if isinstance(default_profile, str) and default_profile in profiles:
            return default_profile

    # Fallback: choose the first declared profile deterministically.
    return next(iter(profiles.keys()))


def _resolve_model_settings(config: dict[str, Any], request: LLMRequest, stage: str) -> dict[str, Any]:
    profiles = config.get("model_profiles", {})
    profile_name = _select_model_profile_name(config, request, stage)
    profile = profiles.get(profile_name, {}) if isinstance(profiles, dict) else {}

    merged: dict[str, Any] = {}
    for source in (
        config.get("remote_model", {}),
        config.get("model", {}),
        profile,
    ):
        if isinstance(source, dict):
            merged.update(source)

    if isinstance(request.parameters.get("api_base"), str):
        merged["api_base"] = request.parameters["api_base"]
    if isinstance(request.parameters.get("model_name"), str):
        merged["model_name"] = request.parameters["model_name"]

    return {
        "profile_name": profile_name or "default",
        "api_base": merged.get("api_base", "http://localhost:8013/v1"),
        "model_name": merged.get("model_name")
        or merged.get("model")
        or request.model_name
        or "qwen3.5-4b",
        "timeout_seconds": float(merged.get("timeout_seconds", 120.0)),
        "temperature": float(request.parameters.get("temperature", merged.get("temperature", 0.0))),
        "max_tokens": int(request.parameters.get("max_tokens", merged.get("max_tokens", merged.get("max_new_tokens", 1024)))),
        "backend": merged.get("backend", "openai"),
        "api_key": merged.get("api_key", ""),
        "supports_native_tools": bool(merged.get("supports_native_tools", False)),
    }


def _remote_temperature(config: dict[str, Any], request: LLMRequest) -> float:
    if request.parameters.get("temperature") is not None:
        return float(request.parameters["temperature"])
    remote_model = config.get("remote_model", {})
    if isinstance(remote_model, dict):
        temperature = remote_model.get("temperature")
        if isinstance(temperature, (int, float)):
            return float(temperature)
    generation = config.get("generation", {})
    if isinstance(generation, dict) and isinstance(generation.get("temperature"), (int, float)):
        return float(generation["temperature"])
    return 0.0


def evaluate_benchmark(config: BenchmarkConfig, artifact_dir: str | None = None) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    if not config.test_cases_path:
        return results

    test_cases_path = Path(config.test_cases_path)
    if not test_cases_path.exists():
        raise FileNotFoundError(f"benchmark test_cases_path not found: {test_cases_path}")

    cases = json.loads(test_cases_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError("benchmark test cases must be a JSON list")

    for model_name in config.models:
        llm = LocalAgentLLM(mode="mock", artifact_dir=artifact_dir, model_name=model_name)
        total_latency = 0.0
        total_tokens = 0
        correct = 0
        details: list[dict[str, Any]] = []

        for case in cases:
            request = LLMRequest.model_validate(case["request"])
            expected_tool_names = set(case.get("expected_tool_names") or [])
            expected_plan = bool(case.get("expect_plan", False))
            response = llm.chat(request)
            total_latency += response.latency_ms
            total_tokens += response.usage.total_tokens if response.usage else 0
            predicted_tools = [call.name for call in (response.parsed_message.tool_calls or [])]
            tool_ok = True
            if expected_plan:
                tool_ok = bool(response.parsed_message and response.parsed_message.plan)
            elif expected_tool_names:
                tool_ok = expected_tool_names.issubset(set(predicted_tools))
            if tool_ok:
                correct += 1
            details.append(
                {
                    "input": request.messages[-1].content if request.messages else "",
                    "predicted_tools": predicted_tools,
                    "expected_tool_names": sorted(expected_tool_names),
                    "expected_plan": expected_plan,
                    "latency_ms": response.latency_ms,
                    "total_tokens": response.usage.total_tokens if response.usage else 0,
                    "tool_ok": tool_ok,
                }
            )

        sample_count = len(cases)
        results.append(
            BenchmarkResult(
                model_name=model_name,
                tool_call_accuracy=(correct / sample_count) if sample_count else 0.0,
                average_latency_ms=(total_latency / sample_count) if sample_count else 0.0,
                average_token_usage=int(round(total_tokens / sample_count)) if sample_count else 0,
                sample_count=sample_count,
                details=details,
            )
        )

    if artifact_dir:
        ensure_dir(artifact_dir)
        write_json([_model_dump(item) for item in results], Path(artifact_dir) / "b4_benchmark_results.json")
    return results


def _parse_plan_output(raw_text: str) -> Plan:
    last_error: Exception | None = None
    for candidate in _json_candidates(raw_text):
        try:
            obj = json.loads(candidate)
            if not isinstance(obj, dict):
                raise ValueError("plan output JSON must be an object")
            if "goal" not in obj or "steps" not in obj:
                raise ValueError("plan output JSON must contain goal and steps")
            plan = Plan.model_validate(obj)
            if not plan.steps:
                raise ValueError("plan output must contain at least one step")
            plan.steps = [_normalize_plan_step(index, step) for index, step in enumerate(plan.steps, 1)]
            return plan
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise ValueError(f"{PLAN_PARSE_ERROR_CONTENT} Last error: {last_error}")


def _fallback_plan(request: LLMRequest) -> Plan:
    goal = _extract_goal(_latest_user_text(request.messages) or _latest_system_text(request.messages) or "Plan-first task")
    if any(token in goal.lower() for token in ["compare", "comparison", "contrast", "report"]):
        steps = [
            PlanStep(step_id=1, description="Collect the relevant source materials for each target.", depends_on=[]),
            PlanStep(step_id=2, description="Extract key facts, metrics, and risk points from each source.", depends_on=[1]),
            PlanStep(step_id=3, description="Compare the extracted facts side by side.", depends_on=[2]),
            PlanStep(step_id=4, description="Write a concise integrated report.", depends_on=[3]),
        ]
    else:
        steps = [
            PlanStep(step_id=1, description="Analyze the user request and identify the main objective.", depends_on=[]),
            PlanStep(step_id=2, description="Split the objective into independent subtasks.", depends_on=[1]),
            PlanStep(step_id=3, description="Merge the subtasks into a final report.", depends_on=[2]),
        ]
    return Plan(goal=goal, steps=steps)


def _parse_ai_message_output(raw_text: str) -> AIMessage:
    # plan 字段现在是合法输出（模型自动路由到子智能体），不再拒绝
    return parse_model_output(raw_text)


def _mock_generate(request: LLMRequest) -> tuple[str, AIMessage]:
    tool_messages = _iter_tool_messages(request.messages)
    if tool_messages:
        ai_message = _answer_from_tool_message(tool_messages[-1])
        return json.dumps(_model_dump(ai_message), ensure_ascii=False), ai_message

    text = _latest_user_text(request.messages)
    names = _tool_names(request.tools_schema)
    lowered = text.lower()

    wants_file = any(token in lowered for token in ["read", "file", "docs/", ".txt", ".md"]) or any(
        token in text for token in ["阅读", "文件", "总结"]
    )
    wants_calc = any(token in text for token in ["算", "等于", "+", "-", "*", "/", "计算"])
    wants_compare = any(token in lowered for token in ["compare", "comparison", "contrast", " vs "]) or any(
        token in text for token in ["对比", "比较", "分析"]
    )

    tool_calls: list[ToolCall] = []

    if wants_compare and (not names or {"file_reader", "calculator"} & names):
        if not names or "file_reader" in names:
            tool_calls.append(
                ToolCall(
                    id="call_mock_file_001",
                    name="file_reader",
                    args={"path": _extract_path(text), "max_chars": 2000},
                )
            )
        if not names or "calculator" in names:
            tool_calls.append(
                ToolCall(
                    id="call_mock_calc_001",
                    name="calculator",
                    args={"expression": _extract_expression(text)},
                )
            )
    elif wants_file and (not names or "file_reader" in names):
        tool_calls.append(
            ToolCall(
                id="call_mock_file_001",
                name="file_reader",
                args={"path": _extract_path(text), "max_chars": 2000},
            )
        )
    elif wants_calc and (not names or "calculator" in names):
        tool_calls.append(
            ToolCall(
                id="call_mock_calc_001",
                name="calculator",
                args={"expression": _extract_expression(text)},
            )
        )

    if tool_calls:
        ai_message = AIMessage(content="", tool_calls=tool_calls)
    else:
        ai_message = AIMessage(
            content="Hello, I am the B4 mock LLM. The mock channel is working.",
            tool_calls=[],
        )

    return json.dumps(_model_dump(ai_message), ensure_ascii=False), ai_message


def _json_candidates(raw_text: str) -> list[str]:
    text = raw_text.strip()
    # 紧凑版（去换行，处理模型输出多行 JSON 的情况）
    compact = re.sub(r'\n\s*', '', text)
    candidates = [text, compact]
    candidates.extend(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL))

    start = text.find("{")
    if start != -1:
        depth = 0
        in_string = False
        escape = False
        for index, char in enumerate(text[start:], start=start):
            if escape:
                escape = False
                continue
            if char == "\\":
                escape = True
                continue
            if char == '"':
                in_string = not in_string
            if in_string:
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : index + 1])
                    break
    return candidates


def parse_model_output(raw_text: str) -> AIMessage:
    last_error: Exception | None = None
    for candidate in _json_candidates(raw_text):
        try:
            obj = json.loads(candidate)
            if not isinstance(obj, dict):
                raise ValueError("model output JSON must be an object")
            content = obj.get("content", "")
            tool_calls = obj.get("tool_calls", obj.get("tool_call", []))
            if tool_calls is None:
                tool_calls = []
            if isinstance(tool_calls, dict):
                tool_calls = [tool_calls]
            if not isinstance(content, str):
                content = str(content)
            normalized_calls = [
                ToolCall(
                    id=str(call.get("id") or f"call_{index:03d}"),
                    name=str(call["name"]),
                    args=call.get("args") or {},
                )
                for index, call in enumerate(tool_calls, 1)
            ]
            has_content = bool(content.strip())
            has_tools = bool(normalized_calls)

            # ── 提取 plan 字段（模型自动路由到子智能体） ──
            raw_plan = obj.get("plan")
            plan_json: str | None = None
            # 只有包含 goal+steps 的完整 plan 才视为真 plan，空对象/null 都忽略
            if raw_plan and isinstance(raw_plan, dict) and raw_plan.get("goal") and raw_plan.get("steps"):
                plan_json = json.dumps(raw_plan, ensure_ascii=False)

            # plan 与 tool_calls 互斥（Schema B 和 Schema C 不能共存）
            if has_tools and plan_json:
                raise ValueError("AIMessage cannot contain both tool_calls and plan")
            if has_tools and has_content:
                raise ValueError("AIMessage cannot contain both content and tool_calls")

            return AIMessage(
                content=content,
                tool_calls=normalized_calls if has_tools else None,
                plan=plan_json,
            )
        except Exception as exc:  # noqa: BLE001 - try all model-output candidates.
            last_error = exc
    raise ValueError(f"{PARSE_ERROR_CONTENT} Last error: {last_error}")


class LocalAgentLLM:
    """B4 decision engine.

    Stage 1 uses mock mode to validate the LLMRequest -> LLMResponse contract.
    The parser and artifact-writing path are kept here so prompt_json mode can be
    added without changing B1's integration surface.
    """

    def __init__(
        self,
        model_config_path: str | None = None,
        mode: str = "mock",
        artifact_dir: str | None = None,
        model_name: str = "qwen3.5-4b",
    ) -> None:
        self.model_config_path = model_config_path
        self.mode = mode
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self.model_name = model_name
        self.call_count = 0

    def chat(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        self.call_count += 1
        config = _load_remote_settings(self.model_config_path)
        model_settings = _resolve_model_settings(config, request, "plan" if request.mode == "plan_first" else "normal")

        if request.mode == "plan_first":
            if self.mode == "mock":
                raw_text, ai_message = _build_mock_plan(request)
            elif self.mode == "prompt_json":
                raw_text = self._generate_remote_text(
                    config,
                    _build_plan_prompt_messages(request.messages),
                    request,
                    stage="plan",
                )
                try:
                    plan = _parse_plan_output(raw_text)
                except Exception:
                    plan = _fallback_plan(request)
                ai_message = AIMessage(
                    content="I have generated a DAG plan for downstream execution.",
                    plan=plan.model_dump_json(ensure_ascii=False),
                    tool_calls=None,
                )
            else:
                raise ValueError("LocalAgentLLM mode must be 'mock' or 'prompt_json'.")
            finish_reason = "plan"
        elif self.mode == "mock":
            raw_text, ai_message = _mock_generate(request)
            finish_reason = "tool_calls" if ai_message.tool_calls else "stop"
        elif self.mode == "prompt_json":
            if _tool_calling_mode(config, request) == "native_tools" and model_settings.get("supports_native_tools"):
                try:
                    raw_text, ai_message = self._generate_native_tools(request, config)
                except Exception:
                    raw_text = self._generate_remote_text(
                        config,
                        _build_normal_prompt_messages(request.messages, request.tools_schema),
                        request,
                        stage="normal",
                    )
                    ai_message = self._parse_normal_response(raw_text, request)
            else:
                raw_text = self._generate_remote_text(
                    config,
                    _build_normal_prompt_messages(request.messages, request.tools_schema),
                    request,
                    stage="normal",
                )
                ai_message = self._parse_normal_response(raw_text, request)
            finish_reason = "tool_calls" if ai_message.tool_calls else "stop"
        else:
            raise ValueError("LocalAgentLLM mode must be 'mock' or 'prompt_json'.")

        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        usage = UsageStats(
            prompt_tokens=sum(max(1, len(_message_content(message)) // 4) for message in request.messages),
            completion_tokens=max(1, len(raw_text) // 4),
            total_tokens=0,
        )
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens

        response = LLMResponse(
            raw_text=raw_text,
            parsed_message=ai_message,
            model_name=request.model_name or self.model_name,
            latency_ms=latency_ms,
            usage=usage,
            finish_reason=finish_reason,
        )
        self._write_artifacts(request, response)
        return response

    def _generate_remote_text(
        self,
        config: dict[str, Any],
        messages: list[dict[str, Any]],
        request: LLMRequest,
        stage: str = "normal",
    ) -> str:
        """生成远程模型文本 — 根据 backend 自动路由。

        支持后端:
          - openai (默认): OpenAI 兼容 API (vLLM / OpenAI / 等)
          - zhipu: 智谱 AI GLM 模型 (通过 zai SDK)
        """
        settings = _resolve_model_settings(config, request, stage)

        if settings["backend"] == "zhipu":
            api_key = settings["api_key"] or _resolve_zhipu_api_key(config)
            return _post_zhipu_chat_completions(
                api_key,
                messages,
                settings["temperature"],
                settings["max_tokens"],
                settings["timeout_seconds"],
                model_name=settings["model_name"],
            )

        # 默认: OpenAI 兼容 API
        return _post_chat_completions(
            settings["api_base"],
            messages,
            settings["temperature"],
            settings["max_tokens"],
            settings["timeout_seconds"],
            model_name=settings["model_name"],
        )

    def _generate_native_tools(self, request: LLMRequest, config: dict[str, Any]) -> tuple[str, AIMessage]:
        if not request.tools_schema:
            raise ValueError("native_tools mode requires tools_schema")

        settings = _resolve_model_settings(config, request, "normal")
        messages = _message_dicts(request.messages)
        native_tools = _tool_schema_to_native_tools(request.tools_schema)

        # ── 智谱 AI 原生工具路由 ──
        if settings["backend"] == "zhipu":
            api_key = settings["api_key"] or _resolve_zhipu_api_key(config)
            message = _post_zhipu_native_tools(
                api_key,
                messages,
                native_tools,
                settings["temperature"],
                settings["max_tokens"],
                settings["timeout_seconds"],
                model_name=settings["model_name"],
            )
            raw_text = json.dumps(message, ensure_ascii=False)
            ai_message = self._parse_native_tools_message(message)
            return raw_text, ai_message

        # ── OpenAI 兼容原生工具 ──
        payload = {
            "model": settings["model_name"],
            "messages": messages,
            "temperature": settings["temperature"],
            "max_tokens": settings["max_tokens"],
            "tools": native_tools,
            "tool_choice": "auto",
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_obj = urllib_request.Request(
            f"{settings['api_base'].rstrip('/')}/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(request_obj, timeout=settings["timeout_seconds"]) as response:
                body = response.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Remote model server returned HTTP {exc.code}: {detail}") from exc
        except urllib_error.URLError as exc:
            raise RuntimeError(f"Failed to reach remote model server: {exc}") from exc

        parsed = json.loads(body)
        message = parsed["choices"][0]["message"]
        raw_text = json.dumps(message, ensure_ascii=False)
        ai_message = self._parse_native_tools_message(message)
        return raw_text, ai_message

    def _parse_native_tools_message(self, message: dict[str, Any]) -> AIMessage:
        content = str(message.get("content", "") or "")
        raw_tool_calls = message.get("tool_calls") or []
        if isinstance(raw_tool_calls, dict):
            raw_tool_calls = [raw_tool_calls]
        tool_calls: list[ToolCall] = []
        for index, item in enumerate(raw_tool_calls, 1):
            function = item.get("function", {}) if isinstance(item, dict) else {}
            args = function.get("arguments", {}) if isinstance(function, dict) else {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"arguments": args}
            tool_calls.append(
                ToolCall(
                    id=str(item.get("id") or f"call_{index:03d}"),
                    name=str(function.get("name") or item.get("name") or f"tool_{index:03d}"),
                    args=args if isinstance(args, dict) else {},
                )
            )
        if content.strip() and tool_calls:
            raise ValueError("native tool response cannot contain both content and tool_calls")
        return AIMessage(content=content, tool_calls=tool_calls or None)

    def _parse_normal_response(self, raw_text: str, request: LLMRequest) -> AIMessage:
        try:
            return _parse_ai_message_output(raw_text)
        except Exception as e:
            if request.mode == "plan_first":
                raise
            # JSON 解析失败时，尝试从原始文本中提取 content 字段
            # （模型有时输出含中文引号的 JSON，json.loads 会失败）
            clean = raw_text.strip()
            if clean:
                # 尝试匹配 {"content": "..." 模式，即使 JSON 不合法也能提取
                # 尝试子串提取（不依赖 JSON 解析，处理未转义引号 / 无空格 JSON）
                import re as _re
                m = _re.search(r'"content"\s*:\s*"(.*?)"\s*[,}]', clean, _re.DOTALL)
                if m:
                    extracted = m.group(1).replace('\\"', '"').replace('\\n', '\n')
                    logger.info("Recovered content from malformed JSON")
                    return AIMessage(content=extracted, tool_calls=[])
                # 试提取 tool_calls
                tc_start = clean.find('"tool_calls": ')
                if tc_start != -1:
                    try:
                        tc_json = clean[tc_start + len('"tool_calls": '):].strip()
                        # Simple bracket extract for tool_calls array
                        bracket_start = tc_json.find('[')
                        if bracket_start != -1:
                            depth = 0
                            for i, ch in enumerate(tc_json[bracket_start:], bracket_start):
                                if ch == '[':
                                    depth += 1
                                elif ch == ']':
                                    depth -= 1
                                    if depth == 0:
                                        tc_data = json.loads(tc_json[bracket_start:i+1])
                                        if tc_data:
                                            tool_calls = [
                                                ToolCall(
                                                    id=str(tc.get("id", f"call_{j:03d}")),
                                                    name=tc.get("name", "unknown"),
                                                    args=tc.get("args", {}),
                                                )
                                                for j, tc in enumerate(tc_data)
                                            ]
                                            return AIMessage(content="", tool_calls=tool_calls)
                    except Exception:
                        pass
                # 完全无法识别 JSON 结构 → 用原始文本
                logger.info(f"Model output not JSON, using raw text. Reason: {e}")
                return AIMessage(content=clean, tool_calls=[])
            return AIMessage(content=PARSE_ERROR_CONTENT, tool_calls=[])

    def _write_artifacts(self, request: LLMRequest, response: LLMResponse) -> None:
        if not self.artifact_dir:
            return
        ensure_dir(self.artifact_dir)
        stem = f"call_{self.call_count:03d}"
        write_json(
            {
                "mode": self.mode,
                "raw_text": response.raw_text,
                "status": "success" if response.parsed_message else "error",
                "model_name": response.model_name,
                "generated_at": now_iso(),
            },
            self.artifact_dir / f"{stem}_raw_model_output.json",
        )
        write_json(
            _model_dump(response.parsed_message),
            self.artifact_dir / f"{stem}_ai_message.json",
        )
        append_jsonl(
            {
                "timestamp": now_iso(),
                "mode": self.mode,
                "message_count": len(request.messages),
                "finish_reason": response.finish_reason,
                "latency_ms": response.latency_ms,
            },
            self.artifact_dir / "llm_run_log.jsonl",
        )


def generate_ai_message(request: LLMRequest, mode: str = "mock", artifact_dir: str | None = None) -> LLMResponse:
    return LocalAgentLLM(mode=mode, artifact_dir=artifact_dir).chat(request)
