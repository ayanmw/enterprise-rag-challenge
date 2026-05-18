import json
import re
from typing import Any, Dict, List, Literal, Union

from openai import OpenAI

from rag.config import RagConfig
from rag.models import Chunk, Question, SourceReference, StructuredAnswer


class AnswerGenerator:
    """使用 LLM 根据检索到的上下文生成结构化答案"""

    def __init__(self, config: RagConfig):
        self.config = config
        self.client = OpenAI(
            api_key=config.dashscope_api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

    def generate(self, question: Question, chunks: List[Chunk]) -> StructuredAnswer:
        """根据问题和相关 chunk 生成答案"""
        if not chunks:
            return self._na_answer(question)

        context = self._build_context(chunks)
        prompt = self._build_prompt(question, context)

        try:
            response = self.client.chat.completions.create(
                model=self.config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            text = response.choices[0].message.content or ""
            answer = self._parse_response(text, question, chunks)
        except Exception:
            answer = self._na_answer(question)

        return answer

    def generate_batch(
        self, questions: List[Question], chunk_lists: List[List[Chunk]]
    ) -> List[StructuredAnswer]:
        """批量生成答案"""
        results = []
        for i, (q, chunks) in enumerate(zip(questions, chunk_lists)):
            print(f"  [{i + 1}/{len(questions)}] 生成答案: {q.text[:60]}...")
            ans = self.generate(q, chunks)
            results.append(ans)
        return results

    def _build_context(self, chunks: List[Chunk]) -> str:
        """构建带来源标记的上下文"""
        parts = []
        for i, c in enumerate(chunks):
            marker = f"[{c.pdf_sha1}:{c.page_index}]"
            parts.append(f"{marker}\n{c.text}")
        return "\n\n".join(parts)

    def _build_prompt(self, question: Question, context: str) -> str:
        """构建答案生成 prompt"""
        kind_instructions = {
            "number": '答案必须是纯数字（如 1234567.89），不要逗号、货币符号或百分号。如果原值是百分比，转为小数（如 15.3% 写成 15.3）。',
            "name": "答案必须是单个名称（人名、公司名等）。",
            "names": "答案必须是名称列表，JSON 数组格式。",
            "boolean": "答案必须是 true 或 false（布尔值）。",
        }
        kind_rule = kind_instructions.get(question.kind, "")

        prompt = f"""你是一个专业的问答系统。根据以下上下文回答问题。

## 上下文
{context}

## 问题
{question.text}

## 问题类型
{question.kind}

## 回答规则
1. {kind_rule}
2. 如果上下文中没有足够信息回答该问题，答案填写 "N/A"。
3. 不要编造或推测不存在的信息。
4. 引用来源时，使用上下文中的标记格式 [sha1:page_index]。

请严格按以下 JSON 格式输出（不要包含其他内容）:
{
  "value": 你的答案,
  "references": [
    {{"pdf_sha1": "sha1值", "page_index": 页码数字}}
  ]
}"""
        return prompt

    def _parse_response(
        self, text: str, question: Question, chunks: List[Chunk]
    ) -> StructuredAnswer:
        """解析 LLM 的 JSON 输出"""
        # 去除 markdown 代码块
        text = re.sub(r"^```(?:json)?\s*", "", text.strip())
        text = re.sub(r"\s*```$", "", text)

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # 尝试找第一个 { ... }
            match = re.search(r"\{[\s\S]*\}", text)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    return self._na_answer(question)
            else:
                return self._na_answer(question)

        value = data.get("value", "N/A")
        refs_raw = data.get("references", [])

        # 类型转换
        if question.kind == "number" and value != "N/A":
            try:
                value = float(value)
            except (ValueError, TypeError):
                value = "N/A"
        elif question.kind == "boolean" and value != "N/A":
            if isinstance(value, str):
                value = value.lower() in ("true", "yes", "1")
            value = bool(value)
        elif question.kind == "names" and value != "N/A":
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    value = [value]
            if not isinstance(value, list):
                value = [str(value)]

        # 构建引用
        references: List[SourceReference] = []
        for ref in refs_raw:
            if isinstance(ref, dict):
                references.append(
                    SourceReference(
                        pdf_sha1=str(ref.get("pdf_sha1", "")),
                        page_index=int(ref.get("page_index", 0)),
                    )
                )

        # 如果返回了 N/A，清空引用
        if value == "N/A":
            references = []

        return StructuredAnswer(
            question_text=question.text,
            kind=question.kind,
            value=value,
            references=references,
        )

    @staticmethod
    def _na_answer(question: Question) -> StructuredAnswer:
        return StructuredAnswer(
            question_text=question.text,
            kind=question.kind,
            value="N/A",
            references=[],
        )
