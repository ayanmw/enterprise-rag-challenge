"""Enterprise RAG Challenge — RAG 系统 CLI 入口"""
import json
import time
from pathlib import Path

import click

from rag.config import RagConfig
from rag.embedding.embedder import EmbeddingService
from rag.index.indexer import IndexBuilder, get_parser
from rag.logging import setup_logging
from rag.models import Chunk, Question
from rag.pdf_parser.base import PdfParser


# 初始化日志（所有命令共享）
setup_logging()


@click.group()
@click.option("--round", "round_name", default=None,
              type=click.Choice(["round1", "round2"]),
              help="数据集轮次 (round1=20PDF/40题, round2=100PDF/100题)")
@click.pass_context
def cli(ctx, round_name):
    """Enterprise RAG Challenge — RAG 系统"""
    ctx.ensure_object(dict)
    ctx.obj["round_name"] = round_name


def _get_config(ctx: click.Context | None = None, **overrides):
    """获取配置，支持 --round 覆盖 dataset_round"""
    cfg = RagConfig()
    round_name = overrides.pop("round_name", None)
    if ctx and ctx.obj:
        # Walk up context to find the group-level round_name
        c = ctx
        while c:
            if c.obj and c.obj.get("round_name"):
                round_name = c.obj.get("round_name")
                break
            c = c.parent
    if round_name:
        cfg.dataset_round = round_name
    for key, val in overrides.items():
        if val is not None:
            setattr(cfg, key, val)
    return cfg


def _load_questions(q_path: Path) -> list[Question]:
    """加载问题，适配 Round1 和 Round2 格式"""
    with open(q_path, "r", encoding="utf-8") as f:
        questions_data = json.load(f)
    result: list[Question] = []
    for q in questions_data:
        # Round1: {"question": ..., "schema": ...}
        # Round2: {"text": ..., "kind": ...}
        text = q.get("text") or q.get("question", "")
        kind = q.get("kind") or q.get("schema", "name")
        result.append(Question(text=text, kind=kind))
    return result


@cli.command()
@click.option("--config", default=None, help="配置文件路径")
@click.option("--pdfs-dir", default=None, help="PDF 目录")
@click.option(
    "--parser", default="pypdf2", type=click.Choice(["pypdf2", "docling"]),
    help="PDF 解析器",
)
@click.option("--chunk-size", default=1000, help="分块大小（字符数）")
@click.option("--chunk-overlap", default=200, help="分块重叠（字符数）")
@click.option("--limit", default=0, type=int, help="限制处理的 PDF 数量（0=全部）")
@click.option("--force", is_flag=True, help="强制重新解析已有缓存的 PDF")
@click.pass_context
def index(ctx, config, pdfs_dir, parser, chunk_size, chunk_overlap, limit, force):
    """构建 FAISS + BM25 索引（支持缓存，避免重复消耗 API token）"""
    cfg = _get_config(ctx)
    if pdfs_dir:
        cfg.pdfs_dir = Path(pdfs_dir)
    cfg.pdf_parser = parser
    cfg.chunk_size = chunk_size
    cfg.chunk_overlap = chunk_overlap

    if cfg.faiss_index_path.exists() and not force:
        print(f"发现已有索引: {cfg.faiss_index_path}")
        resp = input("是否重新构建？(y/n): ")
        if resp.lower() != "y":
            p = get_parser(cfg)
            builder = IndexBuilder(cfg, p)
            builder.load()
            print("已加载索引")
            return

    p = get_parser(cfg)
    builder = IndexBuilder(cfg, p)
    builder.build(limit=limit, force=force)


@cli.command()
@click.option("--questions", default=None, help="问题文件路径")
@click.option("--output", default=None, help="输出提交文件路径")
@click.option("--team-email", default="", help="团队邮箱")
@click.option("--submission-name", default="", help="提交名称")
@click.option("--hybrid-alpha", default=0.5, help="BM25 权重")
@click.option("--retrieval-top-k", default=10, help="初始检索数量")
@click.option("--reranker-top-k", default=4, help="重排序后保留数量")
@click.option("--num-query-variations", default=3, help="查询变体数量")
@click.pass_context
def answer(
    ctx, questions, output, team_email, submission_name,
    hybrid_alpha, retrieval_top_k, reranker_top_k, num_query_variations,
):
    """使用 RAG pipeline 回答问题并生成提交文件"""
    from rag.answering.answerer import AnswerGenerator
    from rag.query_expansion.expander import QueryExpander
    from rag.retrieval.hybrid import HybridRetriever
    from rag.retrieval.reranker import BGEReranker
    from rag.submission.generator import SubmissionGenerator

    cfg = _get_config(ctx)
    if questions:
        cfg.questions_path = Path(questions)
    if team_email:
        cfg.team_email = team_email
    if submission_name:
        cfg.submission_name = submission_name
    cfg.hybrid_alpha = hybrid_alpha
    cfg.retrieval_top_k = retrieval_top_k
    cfg.reranker_top_k = reranker_top_k
    cfg.num_query_variations = num_query_variations

    output_path = Path(output) if output else cfg.artifacts_dir / "submission.json"

    p = get_parser(cfg)
    builder = IndexBuilder(cfg, p)
    t_load = time.time()
    vector_store, bm25_retriever = builder.load()
    print(f"索引加载耗时: {time.time() - t_load:.1f}s")

    embedder = EmbeddingService(cfg)
    hybrid = HybridRetriever(vector_store, bm25_retriever, alpha=cfg.hybrid_alpha)

    print("【本地】正在加载 Reranker 模型...")
    reranker = BGEReranker(model_name=cfg.reranker_model)
    expander = QueryExpander(cfg)
    answerer = AnswerGenerator(cfg)
    sub_gen = SubmissionGenerator(cfg)

    question_list = _load_questions(cfg.questions_path)
    print(f"共 {len(question_list)} 个问题")

    t_total = time.time()
    answers = []
    for i, q in enumerate(question_list):
        t_q = time.time()
        print(f"\n[{i + 1}/{len(question_list)}] {q.text[:80]}...")

        # 1. 查询扩展 — 调用 LLM
        print("  [1/4] 查询扩展 【调用 LLM】")
        expansion = expander.expand(q)
        queries = [expansion.original] + expansion.variations
        print(f"        变体: {queries}")

        # 2. 混合检索 — 本地 + API（查询嵌入）
        print("  [2/4] 混合检索 【API: 查询嵌入】")
        seen = set()
        candidate_chunks: list[Chunk] = []
        for query_text in queries:
            results = hybrid.search(query_text, embedder, top_k=cfg.retrieval_top_k)
            for r in results:
                if r.chunk.text not in seen:
                    seen.add(r.chunk.text)
                    candidate_chunks.append(r.chunk)
        print(f"        候选文档: {len(candidate_chunks)} 个")

        # 3. 重排序 — 本地
        print("  [3/4] 重排序 【本地】")
        final_chunks = reranker.rerank(q.text, candidate_chunks, top_k=cfg.reranker_top_k)
        print(f"        Rerank 后: {len(final_chunks)} 个")

        # 4. 生成答案 — 调用 LLM
        print("  [4/4] 生成答案 【调用 LLM】")
        structured_answer = answerer.generate(q, final_chunks)
        print(f"        答案: {structured_answer.value}")
        answers.append(structured_answer)

        elapsed_q = time.time() - t_q
        print(f"        耗时: {elapsed_q:.1f}s")

    t_total = time.time() - t_total
    print(f"\n回答问题总耗时: {t_total:.1f}s ({len(question_list)} 个问题, 平均 {t_total / len(question_list):.1f}s/题)")

    sub_gen.generate(answers, output_path)
    print(f"提交文件已保存: {output_path}")


@cli.command()
@click.option("--submission", required=True, help="提交文件路径")
@click.option("--answers", default=None, help="标准答案文件路径")
@click.pass_context
def evaluate(ctx, submission, answers):
    """评估提交文件，输出评分"""
    from rag.evaluation.evaluator import Evaluator

    cfg = _get_config(ctx)
    if answers:
        cfg.answers_path = Path(answers)

    evaluator = Evaluator(cfg)

    with open(submission, "r", encoding="utf-8") as f:
        sub_data = json.load(f)

    from rag.models import StructuredAnswer

    answers_list = [
        StructuredAnswer(
            question_text=a.get("question_text", ""),
            kind=a.get("kind", "name"),
            value=a.get("value", "N/A"),
            references=[
                {"pdf_sha1": r["pdf_sha1"], "page_index": r["page_index"]}
                for r in a.get("references", [])
            ],
        )
        for a in sub_data.get("answers", [])
    ]

    results = evaluator.evaluate(answers_list)
    Evaluator.print_report(results)

    wrongs = [pq for pq in results["per_question"] if pq.val_score < 1.0]
    if wrongs:
        print(f"\n回答不准确的题目示例 ({min(len(wrongs), 5)} 个):")
        for w in wrongs[:5]:
            print(f"  Q: {w.question[:80]}...")
            print(f"    预测: {w.predicted} | 标准: {w.gt_answers}")


@cli.command()
@click.option("--pdf", required=True, help="单个 PDF 路径")
@click.option(
    "--parser", default="pypdf2", type=click.Choice(["pypdf2", "docling"]),
    help="PDF 解析器",
)
def preview(pdf, parser):
    """预览单个 PDF 的解析结果"""
    cfg = RagConfig()
    cfg.pdf_parser = parser
    p = get_parser(cfg)
    chunks = p.parse(Path(pdf))
    print(f"PDF: {pdf}")
    print(f"解析出 {len(chunks)} 个文本块")
    for i, c in enumerate(chunks[:5]):
        print(f"\n--- Chunk {i} (sha1={c.pdf_sha1[:8]}, page={c.page_index}) ---")
        print(c.text[:300])


@cli.command()
@click.option("--questions", default=None)
@click.option("--output", default=None)
@click.option("--team-email", default="")
@click.option("--submission-name", default="")
@click.option("--parser", default="pypdf2", type=click.Choice(["pypdf2", "docling"]))
@click.option("--limit", default=0, type=int, help="索引阶段限制 PDF 数量（0=全部）")
@click.option("--force", is_flag=True, help="强制重新构建索引")
@click.option("--reranker-model", default="", help="Reranker 模型名")
@click.pass_context
def pipeline(ctx, questions, output, team_email, submission_name, parser, limit, force, reranker_model):
    """一键运行完整 pipeline: index → answer → evaluate"""
    cfg = _get_config(ctx)
    cfg.pdf_parser = parser
    if questions:
        cfg.questions_path = Path(questions)
    if team_email:
        cfg.team_email = team_email
    if submission_name:
        cfg.submission_name = submission_name
    if reranker_model:
        cfg.reranker_model = reranker_model

    output_path = Path(output) if output else cfg.artifacts_dir / "submission.json"
    t0_all = time.time()

    # 1. 构建索引
    print("=" * 60)
    print("Phase 1: 构建索引")
    print("=" * 60)
    p = get_parser(cfg)
    builder = IndexBuilder(cfg, p)
    if cfg.faiss_index_path.exists() and not force:
        print(f"发现已有索引: {cfg.faiss_index_path}")
        builder.load()
    else:
        builder.build(limit=limit, force=force)

    # 2. 回答问题
    print("\n" + "=" * 60)
    print("Phase 2: 回答问题")
    print("=" * 60)

    from rag.answering.answerer import AnswerGenerator
    from rag.query_expansion.expander import QueryExpander
    from rag.retrieval.hybrid import HybridRetriever
    from rag.retrieval.reranker import BGEReranker
    from rag.submission.generator import SubmissionGenerator

    vector_store, bm25_retriever = builder.vector_store, builder.bm25
    embedder = EmbeddingService(cfg)
    hybrid = HybridRetriever(vector_store, bm25_retriever, alpha=cfg.hybrid_alpha)

    print("【本地】正在加载 Reranker 模型...")
    reranker = BGEReranker(model_name=cfg.reranker_model)
    expander = QueryExpander(cfg)
    answerer = AnswerGenerator(cfg)
    sub_gen = SubmissionGenerator(cfg)

    question_list = _load_questions(cfg.questions_path)

    answers = []
    t_answers = time.time()
    for i, q in enumerate(question_list):
        t_q = time.time()
        print(f"\n[{i + 1}/{len(question_list)}] {q.text[:80]}...")

        print("  [1/4] 查询扩展 【调用 LLM】")
        expansion = expander.expand(q)
        queries_list = [expansion.original] + expansion.variations

        print("  [2/4] 混合检索 【API: 查询嵌入】")
        seen = set()
        candidate_chunks: list[Chunk] = []
        for qt in queries_list:
            results = hybrid.search(qt, embedder, top_k=cfg.retrieval_top_k)
            for r in results:
                if r.chunk.text not in seen:
                    seen.add(r.chunk.text)
                    candidate_chunks.append(r.chunk)

        print("  [3/4] 重排序 【本地】")
        final_chunks = reranker.rerank(q.text, candidate_chunks, top_k=cfg.reranker_top_k)

        print("  [4/4] 生成答案 【调用 LLM】")
        sa = answerer.generate(q, final_chunks)
        print(f"  答案: {sa.value}  (耗时 {time.time() - t_q:.1f}s)")
        answers.append(sa)

    t_answers = time.time() - t_answers
    print(f"\n回答问题总耗时: {t_answers:.1f}s ({len(question_list)} 个问题, 平均 {t_answers / len(question_list):.1f}s/题)")
    sub_gen.generate(answers, output_path)

    # 3. 自评估
    print("\n" + "=" * 60)
    print("Phase 3: 自评估")
    print("=" * 60)
    from rag.evaluation.evaluator import Evaluator

    evaluator = Evaluator(cfg)
    results = evaluator.evaluate(answers)
    Evaluator.print_report(results)

    total_all = time.time() - t0_all
    print(f"\n全流程总耗时: {total_all:.1f}s")


if __name__ == "__main__":
    cli()
