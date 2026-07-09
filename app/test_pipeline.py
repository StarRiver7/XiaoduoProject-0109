"""测试评估流水线：验证 evaluator.py 和 pipeline.py 的核心功能。"""

import unittest
from unittest.mock import patch, MagicMock

from evaluator import EvalResult
import pipeline


# ---------------------------------------------------------------------------
# Mock 数据与常量
# ---------------------------------------------------------------------------

MOCK_RESULT = EvalResult(
    faithfulness=1,
    accuracy_completeness=4,
    tone=2,
    reasoning="Mocked success reason",
)

# 新评分公式下的期望综合分: 1*40 + (4/5)*40 + (2/3)*20 = 85.333...
EXPECTED_SCORE: float = 40.0 + (4 / 5) * 40 + (2 / 3) * 20


def _fake_case(idx: int) -> dict:
    """构造一条模拟的已配对评估数据。"""
    return {
        "id": f"case_{idx:02d}",
        "query": f"测试问题 {idx}",
        "reply": f"测试回复 {idx}",
        "ref": f"人工参考 {idx}",
        "notes": f"标注备注 {idx}",
    }


FAKE_CASES = [_fake_case(i) for i in range(1, 21)]


# ---------------------------------------------------------------------------
# 测试 1：单条评估
# ---------------------------------------------------------------------------


class TestSingleEvaluation(unittest.TestCase):
    """验证 evaluate_case 在 LLM 正常响应时返回结构化对象。"""

    @patch("evaluator._build_judge_chain")
    def test_returns_correct_eval_result(self, mock_build):
        mock_structured = MagicMock()
        mock_structured.return_value = MOCK_RESULT
        mock_structured.invoke.return_value = MOCK_RESULT
        mock_build.return_value = mock_structured

        result = pipeline.evaluate_case("问题", "回复", "参考")

        self.assertIsInstance(result, EvalResult)
        self.assertEqual(result.faithfulness, 1)
        self.assertEqual(result.accuracy_completeness, 4)
        self.assertEqual(result.tone, 2)
        self.assertEqual(result.reasoning, "Mocked success reason")


# ---------------------------------------------------------------------------
# 测试 2：流水线集成
# ---------------------------------------------------------------------------


class TestPipelineIntegration(unittest.TestCase):
    """验证 20 条数据 + mock LLM 的完整流水线不崩溃。"""

    @patch("pipeline.time.sleep")
    @patch("pipeline.evaluate_case", return_value=MOCK_RESULT)
    @patch("pipeline.load_data", return_value=FAKE_CASES)
    def test_full_pipeline_produces_report(self, mock_load, mock_eval, mock_sleep):
        paired = pipeline.load_data()
        self.assertEqual(len(paired), 20)

        results = pipeline.run_evaluation(paired)
        self.assertEqual(len(results), 20)

        stats = pipeline.compute_stats(results)
        self.assertEqual(stats["total"], 20)
        self.assertEqual(stats["success"], 20)
        self.assertEqual(stats["failed"], 0)
        self.assertAlmostEqual(stats["avg_faithfulness"], 1.0)
        self.assertAlmostEqual(stats["avg_accuracy"], 4.0)
        self.assertAlmostEqual(stats["avg_tone"], 2.0)
        self.assertAlmostEqual(stats["avg_final"], EXPECTED_SCORE, places=1)

        report = pipeline.generate_report(results, stats)
        self.assertIsInstance(report, str)
        self.assertIn("自动回复质量评估报告", report)
        self.assertIn("失败 **0** 条", report)
        self.assertIn("Mocked success reason", report)
        self.assertIn("100", report)  # 新满分 100 出现在报告中


# ---------------------------------------------------------------------------
# 测试 3：容错性
# ---------------------------------------------------------------------------


class TestPipelineResilience(unittest.TestCase):
    """验证第 5 条异常时，流水线跳过该条并继续评估剩余 15 条。"""

    @patch("pipeline.time.sleep")
    @patch("pipeline.load_data", return_value=FAKE_CASES)
    @patch("pipeline.evaluate_case")
    def test_skips_failed_case_and_completes_rest(
        self, mock_eval, mock_load, mock_sleep
    ):
        call_count = 0

        def side_effect(query, reply, ref):
            nonlocal call_count
            call_count += 1
            if call_count == 5:
                raise RuntimeError("模拟 LLM 第 5 次调用失败")
            return MOCK_RESULT

        mock_eval.side_effect = side_effect

        paired = pipeline.load_data()
        results = pipeline.run_evaluation(paired)
        stats = pipeline.compute_stats(results)
        report = pipeline.generate_report(results, stats)

        # 20 条全部走完，19 成功 + 1 失败
        self.assertEqual(len(results), 20)
        self.assertEqual(stats["success"], 19)
        self.assertEqual(stats["failed"], 1)

        # 失败的那条 score 标记为 -1，eval 为 None
        failed_cases = [r for r in results if r["eval"] is None]
        self.assertEqual(len(failed_cases), 1)
        self.assertEqual(failed_cases[0]["id"], "case_05")
        self.assertEqual(failed_cases[0]["score"], -1.0)
        self.assertIn("模拟 LLM 第 5 次调用失败", failed_cases[0]["error"])

        # 报告中能正确体现 1 条失败
        self.assertIn("失败 **1** 条", report)

        # time.sleep 被调用了 19 次（前 19 条之间各一次，最后一条不 sleep）
        self.assertEqual(mock_sleep.call_count, 19)


# ---------------------------------------------------------------------------
# 测试 4：幻觉否决机制
# ---------------------------------------------------------------------------


class TestVetoMechanism(unittest.TestCase):
    """验证 faithfulness=0 时综合分强制为 0。"""

    def test_veto_when_faithfulness_zero(self):
        result = EvalResult(
            faithfulness=0,
            accuracy_completeness=5,
            tone=3,
            reasoning="存在幻觉",
        )
        score = pipeline.compute_final_score(result)
        self.assertEqual(score, 0.0)

    def test_normal_score_when_faithful(self):
        result = EvalResult(
            faithfulness=1,
            accuracy_completeness=5,
            tone=3,
            reasoning="无幻觉",
        )
        score = pipeline.compute_final_score(result)
        self.assertAlmostEqual(score, 100.0, places=1)


if __name__ == "__main__":
    unittest.main()
