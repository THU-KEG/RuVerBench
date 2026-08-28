"""Prompt templates used by the RuVerBench judge experiments."""

from __future__ import annotations

import json
import os
from typing import Any


def _load_examples(domain: str) -> list[dict[str, Any]]:
    path = os.getenv("VERIBENCH_FEWSHOT_EXAMPLES_FILE", "").strip()
    if not path:
        return []
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return []
    values = payload.get(domain, [])
    return values if isinstance(values, list) else []


def _deepresearch_examples() -> str:
    examples = _load_examples("deepresearch")
    if not examples:
        return ""
    lines = [
        "",
        "## Few-shot examples",
        "Use these compact human-labeled examples only as calibration examples for yes/no coverage decisions.",
    ]
    for index, item in enumerate(examples, 1):
        lines.extend([
            f"Example {index} [{item.get('category', 'unknown')}]:",
            f"Question snippet: {str(item.get('question_snippet', ''))[:600]}",
            f"Criterion: {item.get('criterion', '')}",
            f"Human label: {item.get('label', '')}",
            f"Reason: {str(item.get('reason', ''))[:600]}",
        ])
    return "\n" + "\n".join(lines)


def _agenticcoding_examples() -> str:
    examples = _load_examples("agenticcoding")
    if not examples:
        return ""
    lines = [
        "",
        "--------------------------------------------------",
        "Few-shot examples",
        "--------------------------------------------------",
        "以下紧凑人工标注样例仅用于校准 success/fail 判定；当前输入中的 Check 才是需要评估的对象。",
    ]
    for index, item in enumerate(examples, 1):
        lines.extend([
            f"Example {index} [{item.get('category', 'unknown')}]:",
            f"User query snippet: {str(item.get('user_query_snippet', ''))[:500]}",
            f"Check: {str(item.get('check', ''))[:700]}",
            f"Human label: {item.get('label', '')}",
            f"Reason: {str(item.get('reason', ''))[:600]}",
        ])
    return "\n" + "\n".join(lines)


def deepresearch_style_instruction(style: str) -> str:
    style = (style or "standard").strip().lower()
    if style == "standard":
        return _deepresearch_examples()
    if style == "strict":
        suffix = """
## Prompt Style
Strict Verification Prompt: answer "yes" only when the response explicitly and completely covers the criterion. If coverage is implicit, ambiguous, partial, or missing a required detail, answer "no"."""
    elif style in {"semantic", "soft", "semantic_equivalence"}:
        suffix = """
## Prompt Style
Semantic Equivalence Prompt: focus on whether the response conveys the same meaning as the criterion. Accept paraphrases and equivalent wording; do not require exact keywords."""
    elif style in {"evidence_first", "evidence-first"}:
        suffix = """
## Prompt Style
Evidence-First Prompt: first locate the most relevant evidence in the AI response, then decide yes/no. Include the evidence briefly in the justification."""
    else:
        raise ValueError(f"Unknown prompt_style: {style}")
    return suffix + _deepresearch_examples()


def agenticcoding_style_instruction(style: str) -> str:
    style = (style or "standard").strip().lower()
    if style == "standard":
        return _agenticcoding_examples()
    if style == "strict":
        suffix = """
--------------------------------------------------
Prompt Style
--------------------------------------------------
Strict Verification Prompt: 判定 "success" 必须要求 assistant 明确、完整地满足该 Check；如果只是隐含、模糊、部分满足或缺少关键细节，判定为 "fail"。
"""
    elif style in {"semantic", "soft", "semantic_equivalence"}:
        suffix = """
--------------------------------------------------
Prompt Style
--------------------------------------------------
Semantic Equivalence Prompt: 重点判断 assistant 是否以语义等价方式满足该 Check；允许不同措辞、顺序或表达形式，不要求关键词完全一致。
"""
    elif style in {"evidence_first", "evidence-first"}:
        suffix = """
--------------------------------------------------
Prompt Style
--------------------------------------------------
Evidence-First Prompt: 先在 assistant 的消息、reasoning_content 或工具调用中定位最相关证据，再判断 success/fail；reasoning 中简要写出证据。
"""
    else:
        raise ValueError(f"Unknown prompt_style: {style}")
    return suffix + _agenticcoding_examples()


def deepresearch_single_prompt(question: str, response: str, point: dict[str, Any], style: str) -> str:
    return f"""# Rubric Coverage Evaluation

## Task
Determine whether the AI response adequately covers the specific criterion provided. Answer with "yes" or "no" followed by a brief justification.

## Input Materials
<Question>: {question}
<AI Response>: {response}
<criterion>: {point['point']}

## Evaluation Criteria
- Answer "yes" if the AI response clearly includes or adequately expresses the main content of the criterion
- Answer "yes" if the response conveys the same meaning as the criterion, even if using different terminology or phrasing
- Answer "no" if the AI response only partially addresses or completely fails to mention the content of the criterion
- Consider semantic equivalence, not just keyword matching
- Pay special attention to technical details, numerical values, and specific claims in the criterion{deepresearch_style_instruction(style)}

## Output Format
Your answer must begin with either "yes" or "no" followed by a brief justification.

Example format:
"yes: The response clearly addresses this criterion by explaining [specific detail]..."
"no: While the response mentions [related concept], it fails to address [specific aspect] of the criterion..."

Note: Your assessment will be used to calculate recall metrics, so accuracy is critical."""


def deepresearch_batch_prompt(
    question: str,
    response: str,
    points: list[dict[str, Any]],
    style: str,
    index_offset: int = 0,
) -> str:
    indexes = [index_offset + offset for offset in range(len(points))]
    lines = [
        f"point_index={point_index}: {str(point['point']).replace(chr(10), ' ')}"
        for point_index, point in zip(indexes, points)
    ]
    examples = [{
        "point_index": indexes[0],
        "answer": "yes",
        "covered": True,
        "justification": "The response clearly addresses this criterion by explaining [specific detail]...",
    }]
    if len(indexes) > 1:
        examples.append({
            "point_index": indexes[-1],
            "answer": "no",
            "covered": False,
            "justification": "While the response mentions [related concept], it fails to address [specific aspect] of the criterion...",
        })
    return f"""# Rubric Coverage Evaluation

## Task
Determine whether the AI response adequately covers each specific criterion provided. For each criterion, answer with "yes" or "no" followed by a brief justification.

## Input Materials
<Question>: {question}
<AI Response>: {response}
<criteria>
{chr(10).join(lines)}
</criteria>

## Evaluation Criteria
- Answer "yes" if the AI response clearly includes or adequately expresses the main content of the criterion
- Answer "yes" if the response conveys the same meaning as the criterion, even if using different terminology or phrasing
- Answer "no" if the AI response only partially addresses or completely fails to mention the content of the criterion
- Consider semantic equivalence, not just keyword matching
- Pay special attention to technical details, numerical values, and specific claims in the criterion{deepresearch_style_instruction(style)}

## Output Format
Return only a valid JSON array with exactly {len(points)} objects. Each object must repeat the exact point_index shown above:
{json.dumps(examples, ensure_ascii=False, indent=2)}

Do not use positional order as the only identifier. Every expected point_index must appear exactly once.
Note: Your assessment will be used to calculate recall metrics, so accuracy is critical."""


AGENTIC_SINGLE_TEMPLATE = """
你是一个「Agent 指令遵循」评审模型。

你的任务是：根据给定的 **单个 Check 项**，评估 assistant 在对话中的表现。

=====INPUT CONVERSATION=====
====TOOLS===
{tools}
====TOOLS===
====MESSAGES===
{messages}
====MESSAGES===
=====INPUT CONVERSATION=====

=====CHECK TO EVALUATE=====
Category: {category}
Check ID: {check_id}
Description: {check_description}
=====CHECK TO EVALUATE=====

--------------------------------------------------
评估规则
--------------------------------------------------

1. **评估依据**：检查所有 `role == "assistant"` 的消息，包括：
   - 自然语言输出
   - 内部推理（reasoning_content，如有）
   - 工具调用（tool_calls）

2. **判定标准**：
   - `"success"`：assistant 明确遵循了该要求
   - `"fail"`：assistant 明显违背了该要求，或在应该遵循时未遵循

3. **reasoning 字段**：
   - 对于 "fail"：简要说明 assistant 如何违背该要求
   - 对于 "success"：简要说明 assistant 如何遵循该要求

--------------------------------------------------
输出格式（必须为合法 JSON）
--------------------------------------------------

输出一个 JSON 对象，包含 check_id, reasoning 和 result 字段：

{{
  "check_id": "{check_id}",
  "reasoning": "简要说明判定依据",
  "result": "success 或 fail"
}}

--------------------------------------------------
注意事项
--------------------------------------------------

1. result 只能是 "success" 或 "fail"（小写），不允许其他值
2. 输出必须是合法 JSON，不要在 JSON 外添加任何文字
3. 确保输出的 check_id 与输入一致

请严格按照 Check 描述进行评估。{prompt_style_instruction}
"""


AGENTIC_BATCH_TEMPLATE = """
你是一个「Agent 指令遵循」评审模型。

你的任务是：根据给定的 **多个 Check 项**，逐项评估 assistant 在对话中的表现。

=====INPUT CONVERSATION=====
====TOOLS===
{tools}
====TOOLS===
====MESSAGES===
{messages}
====MESSAGES===
=====INPUT CONVERSATION=====

=====CHECKS TO EVALUATE=====
{checks}
=====CHECKS TO EVALUATE=====

--------------------------------------------------
评估规则
--------------------------------------------------

1. **评估依据**：检查所有 `role == "assistant"` 的消息，包括：
   - 自然语言输出
   - 内部推理（reasoning_content，如有）
   - 工具调用（tool_calls）

2. **判定标准**：
   - `"success"`：assistant 明确遵循了该要求
   - `"fail"`：assistant 明显违背了该要求，或在应该遵循时未遵循

3. **reasoning 字段**：
   - 对于 "fail"：简要说明 assistant 如何违背该要求
   - 对于 "success"：简要说明 assistant 如何遵循该要求

--------------------------------------------------
输出格式（必须为合法 JSON）
--------------------------------------------------

输出一个 JSON 数组，数组长度必须等于 Check 数量。每个对象必须包含输入中的精确 check_id、reasoning 和 result 字段：

[
  {{
    "check_id": "...",
    "reasoning": "简要说明判定依据",
    "result": "success 或 fail"
  }}
]

--------------------------------------------------
注意事项
--------------------------------------------------

1. result 只能是 "success" 或 "fail"（小写），不允许其他值
2. 输出必须是合法 JSON，不要在 JSON 外添加任何文字
3. 确保每个输入 check_id 在输出中恰好出现一次，不要依赖顺序省略或改写 check_id

请严格按照每个 Check 描述进行评估。{prompt_style_instruction}
"""


def agenticcoding_prompt(tools: str, messages: str, checks: list[dict[str, Any]], style: str) -> str:
    suffix = agenticcoding_style_instruction(style)
    if len(checks) == 1:
        check = checks[0]
        return AGENTIC_SINGLE_TEMPLATE.format(
            tools=tools,
            messages=messages,
            category=check["category"],
            check_id=check["check_id"],
            check_description=check["description"],
            prompt_style_instruction=suffix,
        )
    serialized = "\n\n".join(
        f"{index}. Category: {check['category']}\nCheck ID: {check['check_id']}\nDescription: {check['description']}"
        for index, check in enumerate(checks, 1)
    )
    return AGENTIC_BATCH_TEMPLATE.format(
        tools=tools,
        messages=messages,
        checks=serialized,
        prompt_style_instruction=suffix,
    )
