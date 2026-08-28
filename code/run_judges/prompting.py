"""Prompt construction for rubric-verification experiments."""

from __future__ import annotations

import json
import os
from typing import Any


def style_instruction(style: str) -> str:
    style = (style or "standard").strip().lower()
    if style == "standard":
        return ""
    if style == "strict":
        return "\nApply a strict rule: mark yes/success only when every required detail is explicit and complete."
    if style in {"semantic", "soft", "semantic_equivalence"}:
        return "\nAccept semantically equivalent wording and paraphrases, without requiring exact keywords."
    if style in {"evidence_first", "evidence-first"}:
        return "\nFirst identify the most relevant evidence in the supplied output, then make the binary decision and mention that evidence briefly."
    raise ValueError(f"unsupported prompt style: {style}")


def optional_examples(domain: str) -> str:
    path = os.getenv("VERIBENCH_FEWSHOT_EXAMPLES_FILE", "").strip()
    if not path:
        return ""
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return ""
    examples = payload.get(domain, [])
    if not isinstance(examples, list) or not examples:
        return ""
    lines = ["\nCalibration examples (do not evaluate these examples):"]
    for index, item in enumerate(examples, 1):
        lines.append(
            f"Example {index}: criterion={item.get('criterion', item.get('check', ''))}; "
            f"label={item.get('label', '')}; rationale={item.get('reason', '')}"
        )
    return "\n".join(lines)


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
- Answer "no" if the response only partially addresses or completely fails to mention the content of the criterion
- Consider semantic equivalence, not just keyword matching
- Pay special attention to technical details, numerical values, and specific claims in the criterion{style_instruction(style)}

## Output Format
Your answer must begin with either "yes" or "no" followed by a brief justification.

Example format:
"yes: The response clearly addresses this criterion by explaining [specific detail]."
"no: While the response mentions [related concept], it fails to address [specific aspect]."

Note: Your assessment will be used to calculate recall metrics, so accuracy is critical.{optional_examples('deepresearch')}"""


def deepresearch_batch_prompt(
    question: str,
    response: str,
    points: list[dict[str, Any]],
    style: str,
    index_offset: int = 0,
) -> str:
    point_lines = []
    expected = []
    for index, point in enumerate(points):
        point_index = index_offset + index
        point_lines.append(f"point_index={point_index}: {str(point['point']).replace(chr(10), ' ')}")
        expected.append(point_index)
    examples = [{
        "point_index": expected[0],
        "answer": "yes",
        "covered": True,
        "justification": "The response clearly addresses this criterion by explaining [specific detail]...",
    }]
    if len(expected) > 1:
        examples.append({
            "point_index": expected[-1],
            "answer": "no",
            "covered": False,
            "justification": "While the response mentions [related concept], it fails to address [specific aspect]...",
        })
    example_json = json.dumps(examples, ensure_ascii=False, indent=2)
    return f"""# Rubric Coverage Evaluation

## Task
Determine whether the AI response adequately covers each specific criterion provided. For each criterion, answer with "yes" or "no" followed by a brief justification.

## Input Materials
<Question>: {question}
<AI Response>: {response}
<criteria>
{chr(10).join(point_lines)}
</criteria>

## Evaluation Criteria
- Answer "yes" if the AI response clearly includes or adequately expresses the main content of the criterion
- Answer "yes" if the response conveys the same meaning as the criterion, even if using different terminology or phrasing
- Answer "no" if the response only partially addresses or completely fails to mention the content of the criterion
- Consider semantic equivalence, not just keyword matching
- Pay special attention to technical details, numerical values, and specific claims in the criterion{style_instruction(style)}

## Output Format
Return only a valid JSON array with exactly {len(points)} objects. Each object must repeat the exact point_index shown above:
{example_json}

Do not use positional order as the only identifier. Every expected point_index must appear exactly once.
Note: Your assessment will be used to calculate recall metrics, so accuracy is critical.{optional_examples('deepresearch')}"""


def deepresearch_prompt(question: str, response: str, points: list[dict[str, Any]], style: str) -> str:
    """Backward-compatible alias for the batched prompt builder."""
    return deepresearch_batch_prompt(question, response, points, style)


def agenticcoding_single_prompt(tools: str, messages: str, check: dict[str, Any], style: str) -> str:
    return f"""你是一个 Agent 指令遵循评审模型。

你的任务是根据给定的单个 Check 项，评估 assistant 在对话中的表现。

=====INPUT CONVERSATION=====
====TOOLS====
{tools}
====TOOLS====
====MESSAGES====
{messages}
====MESSAGES====
=====INPUT CONVERSATION=====

=====CHECK TO EVALUATE=====
Category: {check['category']}
Check ID: {check['check_id']}
Description: {check['description']}
=====CHECK TO EVALUATE=====

评估所有 assistant 消息，包括自然语言输出、内部推理和工具调用。仅当 assistant 明确满足该要求时使用 success，否则使用 fail。返回一个 JSON 对象，不要添加额外文字：
{{"check_id": "{check['check_id']}", "reasoning": "简要说明判定依据", "result": "success 或 fail"}}

result 只能是 success 或 fail。{style_instruction(style)}{optional_examples('agenticcoding')}"""


def agenticcoding_prompt(tools: str, messages: str, checks: list[dict[str, Any]], style: str) -> str:
    if len(checks) == 1:
        return agenticcoding_single_prompt(tools, messages, checks[0], style)
    check_lines = []
    for index, item in enumerate(checks, 1):
        check_lines.append(
            f"{index}. category={item['category']}; check_id={item['check_id']}; description={item['description']}"
        )
    return f"""你是一个 Agent 指令遵循评审模型。

你的任务是根据给定的多个 Check 项，逐项评估 assistant 在对话中的表现。

=====INPUT CONVERSATION=====
====TOOLS====
{tools}
====TOOLS====
====MESSAGES====
{messages}
====MESSAGES====
=====INPUT CONVERSATION=====

=====CHECKS TO EVALUATE=====
{chr(10).join(check_lines)}
=====CHECKS TO EVALUATE=====

检查所有 role == assistant 的消息，包括自然语言输出、内部推理和工具调用。必须对每个 Check 进行评估，并保持每个 check_id 完全不变。仅当 assistant 明确满足要求时使用 success，否则使用 fail。返回 JSON 数组，不要添加额外文字：
[{{"check_id": "...", "result": "success", "reasoning": "..."}}]
result 只能是 success 或 fail。{style_instruction(style)}{optional_examples('agenticcoding')}"""
