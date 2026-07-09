"""
客服自动回复质量评估流水线。

编排数据加载、LLM 批量评估、指标聚合与 Markdown 报告生成。
设计目标：单条失败不影响整体、全链路可追踪、输出可审计。

用法::

    python pipeline.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from evaluator import EvalResult, evaluate_case

# ---------------------------------------------------------------------------
# 日志配置 — [TIMESTAMP] [LEVEL] [MODULE] - MESSAGE
# ---------------------------------------------------------------------------

_LOG_FORMAT: Final[str] = "[%(asctime)s] [%(levelname)s] [%(name)s] - %(message)s"
_LOG_DATE_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(
    level=logging.INFO,
    format=_LOG_FORMAT,
    datefmt=_LOG_DATE_FORMAT,
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger: Final = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 路径常量
# ---------------------------------------------------------------------------

_PROJECT_ROOT: Final[Path] = Path(__file__).parent.parent
_DATA_DIR: Final[Path] = _PROJECT_ROOT / "data"
_AUTO_REPLIES_PATH: Final[Path] = _DATA_DIR / "task3_auto_replies.json"
_HUMAN_REF_PATH: Final[Path] = _DATA_DIR / "task3_human_ref.json"
_RESULT_DIR: Final[Path] = _PROJECT_ROOT / "result"
_REPORT_NAME: Final[str] = "自动回复质量评估报告"

# ---------------------------------------------------------------------------
# 评分参数（满分 100）
# ---------------------------------------------------------------------------

_WEIGHT_FAITH: Final[int] = 40      # 幻觉维度权重
_WEIGHT_ACCURACY: Final[int] = 40   # 准确完整度维度权重
_WEIGHT_TONE: Final[int] = 20       # 语气态度维度权重
_TOTAL_WEIGHT: Final[int] = _WEIGHT_FAITH + _WEIGHT_ACCURACY + _WEIGHT_TONE

# 流水线控制
_DELAY_SECONDS: Final[float] = 0.5  # LLM 调用间隔，防限速

# ---------------------------------------------------------------------------
# 1. 数据加载
# ---------------------------------------------------------------------------


def build_report_path() -> Path:
    """生成 result 目录下的时间戳报告路径。"""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return _RESULT_DIR / f"{timestamp}-{_REPORT_NAME}.md"


def load_data() -> list[dict[str, str]]:
    """从 JSON 文件加载自动回复与人工参考答案，并按 id 配对。

    Returns:
        已配对的评估数据列表。每条包含 id、query、reply、ref、notes。

    Raises:
        FileNotFoundError: JSON 数据文件不存在。
        json.JSONDecodeError: JSON 文件格式非法。
    """
    logger.info("加载数据文件: replies=%s, refs=%s", _AUTO_REPLIES_PATH, _HUMAN_REF_PATH)

    with open(_AUTO_REPLIES_PATH, encoding="utf-8") as fh:
        replies: list[dict[str, str]] = json.load(fh)
    with open(_HUMAN_REF_PATH, encoding="utf-8") as fh:
        refs: list[dict[str, str]] = json.load(fh)

    ref_map: dict[str, dict[str, str]] = {r["id"]: r for r in refs}
    paired: list[dict[str, str]] = []

    for item in replies:
        rid: str = item["id"]
        ref = ref_map.get(rid)
        if ref is None:
            logger.warning("未找到 %s 的人工参考答案，跳过该条", rid)
            continue
        paired.append({
            "id": rid,
            "query": item["user_question"],
            "reply": item["auto_reply"],
            "ref": ref["human_reference"],
            "notes": ref.get("annotator_notes", ""),
        })

    logger.info("成功配对 %d / %d 条评估案例", len(paired), len(replies))
    return paired


# ---------------------------------------------------------------------------
# 2. 加权综合评分（满分 100）
# ---------------------------------------------------------------------------


def compute_final_score(result: EvalResult) -> float:
    """计算单条评估结果的加权综合分（满分 100）。

    评分公式::

        Final = F × 40 + (A / 5) × 40 + (T / 3) × 20

    否决机制：当 faithfulness == 0（存在幻觉）时，综合分强制为 0。

    Args:
        result: LLM 输出的结构化评估结果。

    Returns:
        综合分，范围 [0, 100]。
    """
    if result.faithfulness == 0:
        logger.debug("幻觉否决触发 (faithfulness=0)，综合分置零")
        return 0.0

    faith_part: float = result.faithfulness * _WEIGHT_FAITH
    accuracy_part: float = (result.accuracy_completeness / 5) * _WEIGHT_ACCURACY
    tone_part: float = (result.tone / 3) * _WEIGHT_TONE

    return faith_part + accuracy_part + tone_part


# ---------------------------------------------------------------------------
# 3. 批量评估执行
# ---------------------------------------------------------------------------


def run_evaluation(paired: list[dict[str, str]]) -> list[dict[str, Any]]:
    """逐条调用 Judge LLM 评估所有案例。

    单条失败时记录错误日志并跳过，不会中断后续评估。

    Args:
        paired: 已配对的评估数据列表。

    Returns:
        评估结果列表，每条包含原始数据 + eval + score。
        失败条目的 eval 为 None，score 为 -1，error 记录异常信息。
    """
    total: int = len(paired)
    results: list[dict[str, Any]] = []

    logger.info("=" * 60)
    logger.info("开始批量评估，共 %d 条", total)
    logger.info("=" * 60)

    for idx, case in enumerate(paired, start=1):
        case_id: str = case["id"]
        logger.info("[%d/%d] 评估 %s: %.40s...", idx, total, case_id, case["query"])

        try:
            eval_result: EvalResult = evaluate_case(
                case["query"], case["reply"], case["ref"]
            )
            score: float = compute_final_score(eval_result)
            results.append({**case, "eval": eval_result, "score": score})
            logger.info(
                "  -> %s 完成 | F=%d A=%d T=%d | 综合分=%.1f",
                case_id,
                eval_result.faithfulness,
                eval_result.accuracy_completeness,
                eval_result.tone,
                score,
            )
        except Exception as exc:
            logger.error(
                "  -> %s 评估失败: %s", case_id, exc, exc_info=True
            )
            results.append({
                **case,
                "eval": None,
                "score": -1.0,
                "error": str(exc),
            })

        if idx < total:
            time.sleep(_DELAY_SECONDS)

    logger.info("=" * 60)
    logger.info("批量评估完成")
    logger.info("=" * 60)
    return results


# ---------------------------------------------------------------------------
# 4. 指标聚合
# ---------------------------------------------------------------------------


def compute_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    """聚合所有评估结果，计算均值、分布与最差案例。

    Args:
        results: run_evaluation 返回的结果列表。

    Returns:
        包含 all_keys: total, success, failed, avg_*,
        acc_dist, tone_dist, final_dist, worst_3 的统计字典。
    """
    valid: list[dict[str, Any]] = [r for r in results if r["eval"] is not None]
    failed: list[dict[str, Any]] = [r for r in results if r["eval"] is None]

    n: int = len(valid)
    logger.info("统计有效案例: %d, 失败案例: %d", n, len(failed))

    if n == 0:
        logger.warning("无有效评估结果，返回空统计")
        return {
            "total": len(results), "success": 0, "failed": len(failed),
            "avg_faithfulness": 0.0, "avg_accuracy": 0.0,
            "avg_tone": 0.0, "avg_final": 0.0,
            "acc_dist": {}, "tone_dist": {}, "final_dist": {},
            "worst_3": [],
        }

    faith_scores: list[int] = [r["eval"].faithfulness for r in valid]
    acc_scores: list[int] = [r["eval"].accuracy_completeness for r in valid]
    tone_scores: list[int] = [r["eval"].tone for r in valid]
    final_scores: list[float] = [r["score"] for r in valid]

    avg_faith: float = sum(faith_scores) / n
    avg_acc: float = sum(acc_scores) / n
    avg_tone: float = sum(tone_scores) / n
    avg_final: float = sum(final_scores) / n

    # 分布统计
    acc_dist: dict[int, int] = dict(Counter(acc_scores).most_common())
    tone_dist: dict[int, int] = dict(Counter(tone_scores).most_common())

    final_dist: dict[str, int] = Counter()
    for s in final_scores:
        if s == 0:
            final_dist["0 (幻觉否决)"] += 1
        elif s < 40:
            final_dist["0-40 (差)"] += 1
        elif s < 60:
            final_dist["40-60 (中)"] += 1
        elif s < 80:
            final_dist["60-80 (良)"] += 1
        else:
            final_dist["80-100 (优)"] += 1

    worst_3: list[dict[str, Any]] = sorted(valid, key=lambda x: x["score"])[:3]

    stats: dict[str, Any] = {
        "total": len(results),
        "success": n,
        "failed": len(failed),
        "avg_faithfulness": avg_faith,
        "avg_accuracy": avg_acc,
        "avg_tone": avg_tone,
        "avg_final": avg_final,
        "acc_dist": dict(sorted(acc_dist.items())),
        "tone_dist": dict(sorted(tone_dist.items())),
        "final_dist": dict(sorted(final_dist.items())),
        "worst_3": worst_3,
    }

    logger.info(
        "聚合完成: avg_final=%.1f/100, faith_pass=%.1f%%",
        avg_final,
        avg_faith * 100,
    )
    return stats


# ---------------------------------------------------------------------------
# 5. Markdown 报告生成
# ---------------------------------------------------------------------------


def generate_report(results: list[dict[str, Any]], stats: dict[str, Any]) -> str:
    """生成结构化 Markdown 评估报告（中文）。

    Args:
        results: 完整评估结果列表。
        stats: compute_stats 返回的统计字典。

    Returns:
        Markdown 格式的报告文本。
    """
    lines: list[str] = []
    _w = lines.append

    n: int = stats["success"]

    # ---- 报告头部 ----
    _w("# 自动回复质量评估报告\n")
    _w(
        f"> 共评估 **{stats['total']}** 条案例，"
        f"成功 **{stats['success']}** 条，"
        f"失败 **{stats['failed']}** 条\n"
    )
    _w(f"> 评分满分 **100** 分，"
       f"公式: `F×40 + (A/5)×40 + (T/3)×20`，"
       f"幻觉=0 则综合分=0\n")

    # ---- 一、整体平均得分 ----
    _w("## 一、整体平均得分\n")
    _w("| 指标 | 平均分 | 满分 | 说明 |")
    _w("|------|--------|------|------|")
    _w(f"| 幻觉检测 (Faithfulness) | **{stats['avg_faithfulness']:.2f}** | 1 | "
       f"1=无幻觉，0=存在编造 |")
    _w(f"| 准确完整度 (Accuracy) | **{stats['avg_accuracy']:.2f}** | 5 | "
       f"对比人工参考答案的解题能力 |")
    _w(f"| 语气态度 (Tone) | **{stats['avg_tone']:.2f}** | 3 | "
       f"礼貌、共情、专业程度 |")
    _w(f"| **加权综合分 (Final)** | **{stats['avg_final']:.1f}** | 100 | "
       f"`F×40 + (A/5)×40 + (T/3)×20`，幻觉=0 → 0 |\n")

    # ---- 二、分数分布 ----
    _w("## 二、分数分布\n")

    _w("### 准确完整度分布 (1-5 星)\n")
    _w("| 星级 | 数量 | 占比 |")
    _w("|------|------|------|")
    for star in range(1, 6):
        cnt: int = stats["acc_dist"].get(star, 0)
        pct: str = f"{cnt / n * 100:.1f}%" if n else "0%"
        bar: str = "█" * cnt
        _w(f"| {star} 星 | {cnt} | {pct} {bar} |")

    _w("\n### 语气态度分布 (1-3 星)\n")
    _w("| 星级 | 数量 | 占比 |")
    _w("|------|------|------|")
    for star in range(1, 4):
        cnt = stats["tone_dist"].get(star, 0)
        pct = f"{cnt / n * 100:.1f}%" if n else "0%"
        bar = "█" * cnt
        _w(f"| {star} 星 | {cnt} | {pct} {bar} |")

    _w("\n### 加权综合分分布 (满分 100)\n")
    _w("| 区间 | 数量 | 占比 |")
    _w("|------|------|------|")
    for label in [
        "0 (幻觉否决)", "0-40 (差)", "40-60 (中)",
        "60-80 (良)", "80-100 (优)",
    ]:
        cnt = stats["final_dist"].get(label, 0)
        pct = f"{cnt / n * 100:.1f}%" if n else "0%"
        _w(f"| {label} | {cnt} | {pct} |")

    # ---- 三、最差 3 条 ----
    _w("\n## 三、最差 3 条案例详情\n")
    for rank, case in enumerate(stats["worst_3"], start=1):
        ev = case["eval"]
        _w(f"### 第 {rank} 名：{case['id']}（综合分 {case['score']:.1f}）\n")
        _w(f"**用户提问：** {case['query']}\n")
        _w(f"**自动回复：** {case['reply']}\n")
        _w(f"**人工参考：** {case['ref']}\n")
        if case.get("notes"):
            _w(f"**标注备注：** {case['notes']}\n")
        if ev:
            _w("| 维度 | 得分 |")
            _w("|------|------|")
            _w(f"| 幻觉检测 | {ev.faithfulness}/1 |")
            _w(f"| 准确完整度 | {ev.accuracy_completeness}/5 |")
            _w(f"| 语气态度 | {ev.tone}/3 |")
            _w(f"| 综合分 | {case['score']:.1f}/100 |")
            _w(f"\n**AI 评委分析：**\n\n{ev.reasoning}\n")
        else:
            _w(f"**评估失败：** {case.get('error', '未知错误')}\n")
        _w("---\n")

    # ---- 四、全部结果 ----
    _w("## 四、全部评估结果\n")
    _w("| ID | 用户问题 | 幻觉 | 准确 | 语气 | 综合分 |")
    _w("|------|----------|------|------|------|--------|")
    for case in sorted(results, key=lambda x: x["score"], reverse=True):
        q: str = case["query"][:20] + ("..." if len(case["query"]) > 20 else "")
        if case["eval"]:
            ev = case["eval"]
            _w(
                f"| {case['id']} | {q} | {ev.faithfulness} | "
                f"{ev.accuracy_completeness}/5 | {ev.tone}/3 | "
                f"{case['score']:.1f} |"
            )
        else:
            _w(f"| {case['id']} | {q} | -- | -- | -- | 失败 |")

    # ---- 五、结论 ----
    _w("\n## 五、结论与建议\n")
    faith_pct: float = stats["avg_faithfulness"] * 100
    _w(
        f"- **幻觉率**：{100 - faith_pct:.1f}% 的案例存在编造，"
        f"{'整体可信度较好' if faith_pct >= 90 else '需要重点关注 hallucination 问题'}。"
    )
    _w(
        f"- **准确完整度**：平均 {stats['avg_accuracy']:.2f}/5，"
        f"{'整体表现良好' if stats['avg_accuracy'] >= 3.5 else '仍有较大提升空间，建议结合人工参考答案进行 fine-tune'}。"
    )
    _w(
        f"- **语气态度**：平均 {stats['avg_tone']:.2f}/3，"
        f"{'语气表现合格' if stats['avg_tone'] >= 2.0 else '需要加强共情和个性化表达'}。"
    )
    _w(
        f"- **综合建议**：{'当前自动回复质量基本可接受，建议持续监控并优化薄弱环节。' if stats['avg_final'] >= 50 else '当前自动回复质量不达标，建议在扩大覆盖范围前先优化回复策略。'}"
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def main() -> None:
    """流水线主入口：加载 → 评估 → 统计 → 报告。"""
    logger.info("=" * 60)
    logger.info("客服自动回复质量评估流水线启动")
    logger.info("=" * 60)

    paired: list[dict[str, str]] = load_data()
    results: list[dict[str, Any]] = run_evaluation(paired)
    stats: dict[str, Any] = compute_stats(results)
    report: str = generate_report(results, stats)

    _RESULT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = build_report_path()
    report_path.write_text(report, encoding="utf-8")
    logger.info("报告已写入: %s", report_path)

    logger.info("--- 评估摘要 ---")
    logger.info("综合平均分: %.1f / 100", stats["avg_final"])
    logger.info("幻觉检测通过率: %.1f%%", stats["avg_faithfulness"] * 100)
    logger.info(
        "最差案例: %s",
        ", ".join(c["id"] for c in stats["worst_3"]),
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
