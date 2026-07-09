"""
客服自动回复质量评估模块。

基于 LangChain + GPT-4o 的 Judge LLM，对自动回复进行多维度评分。
输出结构化评估结果（Pydantic），用于下游流水线聚合与报告生成。

典型用法::

    from evaluator import evaluate_case
    result = evaluate_case(query, reply, ref)
    print(result.faithfulness, result.accuracy_completeness)
"""

from __future__ import annotations

import json
import os
import logging
from pathlib import Path
from typing import Annotated, Any, Final

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# 加载项目根目录的 .env 文件
load_dotenv(Path(__file__).parent.parent / ".env")

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------

logger: Final = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_MODEL_NAME: Final[str] = os.getenv("LLM_MODEL", "deepseek-chat")
_TEMPERATURE: Final[float] = 0.0
_BASE_URL: Final[str] = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
_MAX_RETRIES: Final[int] = 3
_RETRY_DELAY_SECONDS: Final[float] = 1.0

# ---------------------------------------------------------------------------
# 1. 结构化输出 Schema
# ---------------------------------------------------------------------------


class EvalResult(BaseModel):
    """LLM 评估结果的结构化表示。

    Attributes:
        faithfulness: 幻觉检测。0 表示存在编造，1 表示无幻觉。
        accuracy_completeness: 准确完整度，1-5 星。对比人工参考答案的解题能力。
        tone: 语气态度，1-3 星。礼貌、共情、专业程度。
        reasoning: 逐步推理说明，解释每个维度的评分依据。
    """

    faithfulness: Annotated[
        int,
        Field(
            description=(
                "0 or 1. 1 = no hallucination (all claims are plausible or "
                "supported by the reference). 0 = hallucinated facts "
                "(fabricated features, URLs, rules, or policies not present "
                "in common sense or the reference)."
            ),
        ),
    ]

    accuracy_completeness: Annotated[
        int,
        Field(
            ge=1,
            le=5,
            description=(
                "1-5 stars. How well the reply solves the user's actual "
                "problem compared to the human reference. 5 = fully solves "
                "the problem; 1 = completely misses the point."
            ),
        ),
    ]

    tone: Annotated[
        int,
        Field(
            ge=1,
            le=3,
            description=(
                "1-3 stars. 1 = robotic or rude. 2 = polite but standard. "
                "3 = empathetic, warm, and professional."
            ),
        ),
    ]

    reasoning: Annotated[
        str,
        Field(
            description=(
                "Detailed step-by-step explanation justifying every score "
                "above. Address each dimension (faithfulness, accuracy, tone) "
                "separately."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# 2. Judge LLM 初始化
# ---------------------------------------------------------------------------


def _build_judge_chain() -> ChatOpenAI:
    """构建 Judge LLM。

    Returns:
        ChatOpenAI 实例。输出由本模块解析为 EvalResult。

    Raises:
        RuntimeError: 模型初始化失败时抛出。
    """
    try:
        llm = ChatOpenAI(model=_MODEL_NAME, temperature=_TEMPERATURE, base_url=_BASE_URL)
        logger.info("Judge LLM 初始化完成 (model=%s)", _MODEL_NAME)
        return llm
    except Exception as exc:
        logger.error("Judge LLM 初始化失败: %s", exc)
        raise RuntimeError(f"Judge LLM 初始化失败: {exc}") from exc


# ---------------------------------------------------------------------------
# 3. System Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT: Final[str] = """\
你是一名严谨的客服自动回复质量评估员。

你会收到三个输入：
- user_query：客户的原始问题。
- auto_reply：系统生成的自动回复。
- human_ref：人工客服编写的参考答案。

请从三个维度评估 auto_reply，并返回结构化评分。

### 维度 1：事实忠实度（0 或 1）
检查 auto_reply 是否包含编造事实：
- 是否编造了产品功能、规格参数或网址？
- 是否编造了公司政策、退款规则、处理时效等常识或 human_ref 不支持的信息？
- 是否虚构了服务能力，例如平台没有该能力却承诺“我们会电话回访”？
如果所有表述都合理或有明确依据，评分为 1。
只要发现任何一处幻觉或编造，评分为 0。

### 维度 2：准确性与完整性（1-5 星）
- 回复是否真正解决了用户的核心问题？
- 是否提供了可执行的下一步建议？
- 与 human_ref 对比，是否覆盖了相同的关键点？
- 5 = 完全解决问题，效果接近或优于 human_ref。
- 4 = 基本解决问题，但存在轻微遗漏。
- 3 = 部分回应问题，但缺少一些关键信息。
- 2 = 比较泛泛，基本没有真正解决问题。
- 1 = 完全偏离用户意图。

### 维度 3：语气态度（1-3 星）
- 1 = 机械、冷淡或不礼貌，没有问候和共情，像模板话术。
- 2 = 礼貌且标准，有基本问候和客气表达，但比较通用。
- 3 = 有共情且专业，能理解用户困扰，表达温暖、负责。

### 输出要求
只返回 JSON，不要使用 Markdown 包裹。必须严格使用以下结构：
{{
  "faithfulness": 1,
  "accuracy_completeness": 4,
  "tone": 2,
  "reasoning": "逐项解释每个评分的详细理由。"
}}

请严格评分，只有在回复确实表现优秀时才给高分。"""

_PROMPT_TEMPLATE: Final[ChatPromptTemplate] = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM_PROMPT),
        (
            "human",
            "user_query: {query}\nauto_reply: {reply}\nhuman_ref: {ref}",
        ),
    ],
)


# ---------------------------------------------------------------------------
# 4. 评分校验
# ---------------------------------------------------------------------------


def _clamp_scores(result: EvalResult) -> EvalResult:
    """将 LLM 输出的评分校验到合法范围。

    Args:
        result: LLM 原始输出的 EvalResult。

    Returns:
        校验后的 EvalResult（原地修改并返回）。
    """
    if result.faithfulness not in (0, 1):
        logger.warning(
            "faithfulness 值 %d 超出范围，重置为 0",
            result.faithfulness,
        )
        result.faithfulness = 0

    if not 1 <= result.accuracy_completeness <= 5:
        logger.warning(
            "accuracy_completeness 值 %d 超出范围，钳制到 [1, 5]",
            result.accuracy_completeness,
        )
        result.accuracy_completeness = max(1, min(5, result.accuracy_completeness))

    if not 1 <= result.tone <= 3:
        logger.warning(
            "tone 值 %d 超出范围，钳制到 [1, 3]",
            result.tone,
        )
        result.tone = max(1, min(3, result.tone))

    return result


def _parse_eval_result(raw_result: Any) -> EvalResult:
    """将 LLM 原始响应解析为 EvalResult。

    DeepSeek 当前接口不支持 LangChain 的部分 response_format 结构化输出，
    因此这里用普通文本 JSON 响应加本地 Pydantic 校验来保持兼容性。
    """
    if isinstance(raw_result, EvalResult):
        return raw_result

    content = getattr(raw_result, "content", raw_result)
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )

    text = str(content).strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"LLM 未返回 JSON 对象: {text[:200]}")

    payload = json.loads(text[start : end + 1])
    return EvalResult.model_validate(payload)


# ---------------------------------------------------------------------------
# 5. 公开评估函数
# ---------------------------------------------------------------------------


def evaluate_case(query: str, reply: str, ref: str) -> EvalResult:
    """评估单条客服自动回复的质量。

    内部通过 Judge LLM 对 auto_reply 进行多维度评分，
    并对结果进行范围校验后返回结构化对象。

    Args:
        query: 用户的原始问题。
        reply: 待评估的自动回复。
        ref: 人工编写的参考答案。

    Returns:
        EvalResult 结构化评分对象，包含 faithfulness、
        accuracy_completeness、tone 和 reasoning 四个字段。

    Raises:
        RuntimeError: LLM 调用或输出解析在重试耗尽后仍然失败。
    """
    judge_llm = _build_judge_chain()

    last_error: Exception | None = None

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            logger.info(
                "开始评估 (attempt=%d/%d): query=%.30s...",
                attempt,
                _MAX_RETRIES,
                query,
            )
            messages = _PROMPT_TEMPLATE.format_messages(
                query=query,
                reply=reply,
                ref=ref,
            )
            raw_result = judge_llm.invoke(messages)
            parsed_result = _parse_eval_result(raw_result)
            result = _clamp_scores(parsed_result)
            logger.info(
                "评估完成: faithfulness=%d, accuracy=%d, tone=%d",
                result.faithfulness,
                result.accuracy_completeness,
                result.tone,
            )
            return result

        except Exception as exc:
            last_error = exc
            logger.warning(
                "第 %d 次评估调用失败: %s",
                attempt,
                exc,
            )
            if attempt < _MAX_RETRIES:
                import time
                time.sleep(_RETRY_DELAY_SECONDS)

    raise RuntimeError(
        f"评估失败，已重试 {_MAX_RETRIES} 次: {last_error}"
    ) from last_error
