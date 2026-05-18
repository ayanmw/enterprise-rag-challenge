import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import List

from rag.config import RagConfig
from rag.models import Answer, AnswerSubmission, StructuredAnswer, SourceReference


class SubmissionGenerator:
    """生成符合竞赛格式的提交文件"""

    def __init__(self, config: RagConfig):
        self.config = config

    def generate(
        self,
        answers: List[StructuredAnswer],
        output_path: str | Path,
        team_email: str | None = None,
        submission_name: str | None = None,
    ) -> Path:
        """生成提交 JSON 文件"""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        # 转换为提交格式
        submission_answers = []
        for sa in answers:
            a = Answer(
                question_text=sa.question_text,
                kind=sa.kind,
                value=sa.value,
                references=sa.references,
            )
            submission_answers.append(a)

        submission = AnswerSubmission(
            answers=submission_answers,
            team_email=team_email or self.config.team_email,
            submission_name=submission_name or self.config.submission_name,
            signature="",
            time=datetime.now().strftime("%Y-%m-%d, %H:%M:%S"),
            tsp_signature="",
            submission_digest="",
        )

        # 生成签名：对 answers 内容做 SHA256，取前 8 位
        answers_json = json.dumps(
            [a.model_dump() for a in submission_answers],
            ensure_ascii=False,
            sort_keys=True,
        )
        submission.signature = hashlib.sha256(answers_json.encode()).hexdigest()[:8]

        # 写入文件
        with open(output, "w", encoding="utf-8") as f:
            json.dump(submission.model_dump(), f, ensure_ascii=False, indent=2)

        print(f"提交文件已生成: {output} ({len(submission_answers)} 个答案)")
        return output
