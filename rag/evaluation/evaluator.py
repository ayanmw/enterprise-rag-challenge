import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, RootModel

from rag.config import RagConfig
from rag.models import Answer, CanonicData, PerQuestionResult, StructuredAnswer


class CanonicFile(RootModel):
    root: Dict[str, CanonicData]


class Evaluator:
    """自评估器：复刻 rank.py 的评分逻辑"""

    def __init__(self, config: RagConfig):
        self.config = config
        self.ground_truth: Dict[str, CanonicData] = {}
        self._load_ground_truth()

    def _load_ground_truth(self) -> None:
        """加载标准答案，支持 Round1 (LIST) 和 Round2 (DICT) 格式"""
        with open(self.config.answers_path, "r", encoding="utf-8", errors="replace") as f:
            raw_data = json.load(f)

        if isinstance(raw_data, dict):
            # Round2 格式: Dict[str, CanonicData]
            data = CanonicFile.model_validate({"root": raw_data})
            self.ground_truth = data.root
        elif isinstance(raw_data, list):
            # Round1 格式: List[{"question", "schema", "answer", ...}]
            self.ground_truth = {}
            for item in raw_data:
                q_text = item.get("question", "")
                kind = item.get("schema", "name")
                raw_answers = item.get("answer", [])
                # Round1 answer 可能是混合类型，转为字符串列表
                answers = [str(a) if a is not None else "N/A" for a in raw_answers]
                # Round1 无 reference_pools
                reference_pools = item.get("reference_pools", [])
                self.ground_truth[q_text] = CanonicData(
                    kind=kind,
                    answers=answers,
                    reference_pools=reference_pools,
                )
        else:
            raise ValueError(f"不支持的 answers.json 格式: {type(raw_data)}")

    def evaluate(
        self, answers: List[StructuredAnswer]
    ) -> Dict[str, Any]:
        """对答案进行评分，返回详细结果"""
        index = {a.question_text: a for a in answers}

        per_question: List[PerQuestionResult] = []
        val_score_total = 0.0
        ref_score_total = 0.0
        missing = 0
        no_rank = 0

        for question_text, gt_data in self.ground_truth.items():
            predicted = index.get(question_text)
            if predicted is None:
                missing += 1
                continue

            if not gt_data.answers:
                no_rank += 1
                continue

            # 答案值评分
            val_score = max(
                self._compare(gt_data.kind, a, predicted.value)
                for a in gt_data.answers
            )

            # 引用评分
            predicted_refs = [
                r.pdf_sha1 + ":" + str(r.page_index) for r in predicted.references
            ]
            ref_score = self._score_references(
                predicted_refs, gt_data.reference_pools
            )

            val_score_total += val_score
            ref_score_total += ref_score

            per_question.append(
                PerQuestionResult(
                    question=question_text,
                    kind=gt_data.kind,
                    predicted=predicted.value,
                    gt_answers=gt_data.answers,
                    val_score=val_score,
                    ref_score=ref_score,
                    debug=[f"val: {val_score:.2f}", f"ref: {ref_score:.2f}"],
                )
            )

        total_score = val_score_total + ref_score_total / 2.0
        scored_count = len(per_question)

        return {
            "total_score": total_score,
            "val_score": val_score_total,
            "ref_score": ref_score_total,
            "max_score": scored_count * 2.0,  # val=1 + ref/2=0.5 per question
            "accuracy": f"{total_score / (scored_count * 2.0) * 100:.1f}%" if scored_count else "0%",
            "scored_questions": scored_count,
            "missing": missing,
            "no_rank": no_rank,
            "per_question": per_question,
        }

    @staticmethod
    def _compare(
        schema: Literal["number", "name", "boolean", "names"],
        actual: str,
        predicted: Union[float, str, bool, List[str], Literal["N/A"]],
    ) -> float:
        """与 rank.py compare() 完全一致的评分逻辑"""
        if predicted == "N/A" and actual == "N/A":
            return 1.0

        if actual == "N/A" or predicted == "N/A":
            return 0.0

        if schema == "number":
            try:
                actual = float(actual)
                predicted = float(predicted)
            except ValueError:
                return 0.0

            if abs(predicted - actual) < 0.01 * actual:
                return 1.0
            return 0.0

        elif schema == "boolean":
            return 1.0 if str(actual).lower() == str(predicted).lower() else 0.0

        elif schema == "name":
            return (
                1.0
                if str(actual).strip().lower() == str(predicted).strip().lower()
                else 0.0
            )

        elif schema == "names":
            if isinstance(predicted, str):
                predicted = [p.strip() for p in predicted.split(",")]
            actual_names = [n.strip().lower() for n in str(actual).split(",")]
            predicted_names = [str(p).strip().lower() for p in predicted]
            intersection = len(set(actual_names).intersection(predicted_names))
            union = len(set(actual_names).union(predicted_names))
            return intersection / union if union > 0 else 0.0

        return 0.0

    @staticmethod
    def _score_references(
        predicted_refs: List[str],
        reference_pools: List[List[str]],
    ) -> float:
        """引用评分：每个问题从 1.0 开始扣分"""
        max_ref_score = 1.0

        if len(reference_pools) == 0 and len(predicted_refs) == 0:
            return max_ref_score

        # 检查错误引用
        for p in predicted_refs:
            expected_refs = []
            for pool in reference_pools:
                expected_refs.extend(pool)
            if p not in expected_refs:
                max_ref_score -= 0.1

        # 检查缺失引用池
        for pool in reference_pools:
            found = len(set(predicted_refs).intersection(pool)) > 0
            if not found:
                max_ref_score -= 0.25

        return max(0.0, max_ref_score)

    @staticmethod
    def print_report(results: Dict[str, Any]) -> None:
        """输出评估报告"""
        print("\n" + "=" * 60)
        print("评估报告")
        print("=" * 60)
        print(f"总分: {results['total_score']:.2f}")
        print(f"  答案值评分 (val_score): {results['val_score']:.2f}")
        print(f"  引用评分 (ref_score): {results['ref_score']:.2f}")
        print(f"  准确率: {results['accuracy']}")
        print(f"  已评分问题: {results['scored_questions']}")
        print(f"  缺失问题: {results['missing']}")
        print(f"  无评分问题: {results['no_rank']}")
        print("=" * 60)
