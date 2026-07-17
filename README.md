# B4：Agent LLM 决策模块

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![Lines](https://img.shields.io/badge/Code-1338_lines-orange)](b4_llm/local_agent_llm.py)
[![Modes](https://img.shields.io/badge/Modes-3-purple)](#运行模式)
[![Backends](https://img.shields.io/badge/Backends-OpenAI_%7C_ZhipuAI-green)](b4_llm/local_agent_llm.py)

> **负责人**：程川森（20236445）  
> **所属项目**：A.G.E.N.T — 本地 LLM 驱动的 ReAct Agent 智能体系统（B 方向）  
> **模块角色**：Agent 系统的"大脑"——接收对话上下文和工具列表，通过 LLM 推理输出结构化的决策结果（AIMessage）

---

## 模块概述

B4 是 Agent 系统中的**决策引擎**。上游 B1 传入完整的对话历史和可用工具（LLMRequest），B4 经过模型推理后输出标准化的 AIMessage：

- **直接回答**：`AIMessage(content="答案", tool_calls=[])`
- **工具调用**：`AIMessage(content="", tool_calls=[ToolCall(name="calculator", args={...})])`
- **任务规划**：`AIMessage(plan='{"goal":"...", "steps":[...]}')`

B4 不执行工具、不管理记忆、不操作消息——**只管决策**。工具执行由 B3 负责，B4 只输出"应该调用什么工具、传什么参数"。

### 运行模式

| 模式 | 说明 | 适用场景 |
|------|------|---------|
| `mock` | 固定规则意图识别，无需模型和 GPU | 联调测试、CI 验证、Mock 演示 |
| `prompt_json` | 模型以 JSON 格式返回决策，B4 解析输出 | 生产运行、本地 vLLM / OpenAI API |
| `native_tools` | 模型原生 function calling（智谱 AI GLM） | 高精度工具调用 |

### 决策流程

```
LLMRequest (messages + tools_schema)
  │
  ├─ Mock mode ──→ 关键词意图识别 → ToolCall(name, args)
  │
  ├─ prompt_json ──→ System Prompt 注入 + API 调用
  │                   → JSON 解析 (5种候选策略)
  │                   → AIMessage(content | tool_calls | plan)
  │
  └─ native_tools ──→ 原生 function calling API
                       → 直接返回 tool_calls
```

---

## 项目结构

```
b4_llm/
├── __init__.py              # 导出 LocalAgentLLM / generate_ai_message / parse_model_output
└── local_agent_llm.py       # 核心代码 (1338行)
    │
    ├── LocalAgentLLM         # B4 决策引擎类
    │   ├── chat()            #   LLMRequest → LLMResponse
    │   └── _write_artifacts()#   保存 raw_output + AIMessage 到磁盘
    │
    ├── Mock 引擎
    │   ├── _mock_generate()        # 意图识别 → ToolCall
    │   ├── _answer_from_tool_message() # ToolMessage → 最终回答
    │   └── _build_mock_plan()      # DAG 规划生成
    │
    ├── Prompt JSON 引擎
    │   ├── _build_normal_prompt_messages() # 注入工具 schema + 格式约束
    │   ├── _post_chat_completions()        # OpenAI 兼容 API 调用
    │   └── parse_model_output()            # 多策略 JSON → AIMessage
    │
    ├── Plan & Execute
    │   ├── _build_plan_prompt_messages()   # 规划模式 Prompt
    │   ├── _parse_plan_output()            # Plan JSON 解析
    │   └── _fallback_plan()                # 解析失败兜底
    │
    ├── 多后端支持
    │   ├── _post_zhipu_chat_completions()  # 智谱 AI GLM API
    │   ├── _post_zhipu_native_tools()      # 智谱 AI 原生工具模式
    │   └── _generate_remote_text()         # 后端自动路由
    │
    └── 评测 & 配置
        ├── evaluate_benchmark()           # 多模型横评框架
        └── _resolve_model_settings()      # model_profiles 解析
```

---

## 快速开始

### 环境要求

| 项目 | 要求 |
|------|------|
| Python | 3.10+ |
| 依赖 | pydantic, `urllib.request`, `json`, `re`（标准库） |
| 模型 | Mock 模式不需要；prompt_json 需要 OpenAI 兼容 API |
| GPU | Mock 模式不需要；生产模式取决于模型部署 |

### 使用示例

```python
from agent_project.b4_llm import LocalAgentLLM
from agent_project.core.schemas import LLMRequest, SystemMessage, HumanMessage

# Mock 模式（联调测试，无需 GPU）
llm = LocalAgentLLM(mode="mock")
request = LLMRequest(
    messages=[
        SystemMessage(content="You are a tool-using agent."),
        HumanMessage(content="帮我算 1+2*3"),
    ],
    tools_schema=[],
    mode="normal",
)
response = llm.chat(request)
print(response.parsed_message.tool_calls)
# → [ToolCall(id='call_mock_calc_001', name='calculator', args={'expression': '1+2*3'})]

# prompt_json 模式（生产运行）
llm = LocalAgentLLM(mode="prompt_json", model_config_path="configs/model.yaml")
response = llm.chat(request)
```

### Plan-and-Execute 模式

```python
request = LLMRequest(
    messages=[...],
    mode="plan_first",  # ← 触发 DAG 规划
)

response = llm.chat(request)
plan = json.loads(response.parsed_message.plan)
# plan = {
#   "goal": "compare two files",
#   "steps": [
#     {"step_id": 1, "description": "read file A", "depends_on": []},
#     {"step_id": 2, "description": "read file B", "depends_on": []},  # 并行
#     {"step_id": 3, "description": "compare", "depends_on": [1, 2]},  # 等1和2完成
#   ]
# }
```

---

## 核心能力

### 1. 鲁棒 JSON 解析（5 种候选策略）

模型输出天然不稳定——可能带 markdown 包裹、中文引号、额外说明文字。B4 的 `parse_model_output()` 使用 5 种策略依次尝试：

1. 完整 JSON 直接解析
2. 紧凑 JSON（去换行）
3. Markdown 代码块内的 JSON
4. 括号深度匹配提取
5. 正则子串兜底 → raw text 作为 content（永不崩溃）

### 2. Mock 优先开发

Mock 模式不加载模型，通过关键词匹配识别用户意图——"算"触发 calculator、"read"触发 file_reader、"compare"触发 DAG 规划。让 B1→B3→B4→B3→B2 的全链路在 GPU 就绪前就能跑通。

### 3. Plan-and-Execute DAG 编排

复杂任务不再是一步步串行调用，而是先生成 DAG 执行计划——声明每步的依赖关系（depends_on）。B1 调度器按拓扑顺序并发执行无依赖的步骤，显著提升多步骤任务效率。

### 4. 多模型后端

通过 `model.yaml` 的 `backend` 字段即可切换后端：`openai`（OpenAI 兼容 API / vLLM）或 `zhipu`（智谱 AI GLM）。支持 `model_profiles` 为不同任务阶段配置不同模型。

---

## 在 ReAct 链路中的位置

```
User Input
  → B1(中枢): 初始化 SessionState
    → B3: 遍历 B2 的 SKILL_DEFINITIONS → 生成 tools_schema
    → B4(本模块): chat(LLMRequest) → LLMResponse
        ├─ AIMessage.tool_calls → B3 执行工具 → ToolMessage
        └─ AIMessage.content   → 最终回答
    → B1: 判断循环 or 输出
```

---

## 配置示例（model.yaml）

```yaml
runtime:
  default_mode: prompt_json
  default_tool_calling_mode: prompt_json

model_profiles:
  default:
    backend: openai
    api_base: http://localhost:8013/v1
    model_name: qwen3.5-4b
    temperature: 0.0
    max_tokens: 1024
    timeout_seconds: 120

  zhipu:
    backend: zhipu
    model_name: glm-5.2
    api_key: your-api-key
    supports_native_tools: true
```

---

## 测试结果

| 测试项 | 结果 |
|--------|:--:|
| Mock 意图识别（计算/文件/搜索/对比/记忆） | ✅ PASS |
| JSON 解析（纯JSON/fenced/compact/bracket/regex fallback） | ✅ PASS |
| Plan-and-Execute DAG 生成（Mock + prompt_json） | ✅ PASS |
| 智谱 AI 原生 tools 模式 | ✅ PASS |
| Benchmark 评测框架（多模型 accuracy/latency/token） | ✅ PASS |
| 集成（B1→B3→B4→B3→B2 全链路 ReAct 循环） | ✅ PASS |

![Mock 模式测试](images/b4_mock_test.png)

![JSON 解析测试](images/b4_parse_test.png)

![Plan-and-Execute](images/b4_plan_test.png)

---

## 已知问题与后续改进

| 问题 | 后续改进 |
|------|---------|
| Mock 意图识别为关键词匹配，长尾意图覆盖不足 | 接入轻量分类模型或 embedding 匹配 |
| JSON 解析在极端格式下可能误判 | 增加模式学习的启发式规则 |
| native_tools 仅支持智谱 AI | 扩展 OpenAI/Anthropic 原生 tools 支持 |
| Plan-and-Execute 依赖 B1 调度器正确理解 depends_on | 增加 Plan 合法性校验步骤 |
