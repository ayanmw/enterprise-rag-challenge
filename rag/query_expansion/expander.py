import json
import re
from typing import List

from openai import OpenAI

from rag.config import RagConfig
from rag.models import Question, QueryExpansion


class QueryExpander:
    """使用 LLM 对原始查询生成多个语义等价的变体，提高召回率"""

    def __init__(self, config: RagConfig):
        self.config = config
        self.client = OpenAI(
            api_key=config.dashscope_api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

    def expand(self, question: Question) -> QueryExpansion:
        """对单个问题生成查询变体"""
        prompt = f"""你是一个搜索查询生成器。针对以下关于年度财报的问题，生成{self.config.num_query_variations}个语义等价但用词不同的搜索查询。

问题类型: {question.kind}
问题: {question.text}

请严格按以下 JSON 格式输出（不要包含其他内容）:
[{"查询1"}, "查询2", "查询3"]"""

        try:
            response = self.client.chat.completions.create(
                model=self.config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
            )
            text = response.choices[0].message.content or ""
            variations = self._parse_json_array(text)
        except Exception:
            # 降级：只用原始问题
            variations = []

        return QueryExpansion(
            original=question.text,
            variations=variations[: self.config.num_query_variations],
        )

    def expand_batch(self, questions: List[Question]) -> List[QueryExpansion]:
        """批量扩展"""
        results = []
        for i, q in enumerate(questions):
            print(f"  [{i + 1}/{len(questions)}] 扩展查询: {q.text[:60]}...")
            exp = self.expand(q)
            results.append(exp)
        return results

    @staticmethod
    def _parse_json_array(text: str) -> List[str]:
        """从 LLM 输出中提取 JSON 数组"""
        # 去除 markdown 代码块标记
        text = re.sub(r"^```(?:json)?\s*", "", text.strip())
        text = re.sub(r"\s*```$", "", text)
        # 尝试提取第一个 [ ... ]
        match = re.search(r"\[[\s\S]*\]", text)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, list):
                    return [str(v) for v in parsed]
            except json.JSONDecodeError:
                pass
        # 降级：按行拆分
        return [line.strip() for line in text.strip().split("\n") if line.strip()]
