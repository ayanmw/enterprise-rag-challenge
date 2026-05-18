import hashlib
from pathlib import Path
from typing import Optional

from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.models import Chunk
from rag.pdf_parser.base import PdfParser


class PyPDF2Parser(PdfParser):
    """基于 PyPDF2 的 PDF 解析器（轻量，适合纯文本 PDF）"""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse(self, pdf_path: Path) -> list[Chunk]:
        """逐页提取文本，按页分块并追踪页码"""
        sha1 = self.compute_sha1(pdf_path)
        reader = PdfReader(str(pdf_path))
        chunks: list[Chunk] = []
        chunk_index = 0

        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            # 使用 RecursiveCharacterTextSplitter 对单页文本分块
            splitter = RecursiveCharacterTextSplitter(
                separators=["\n\n", "\n", ". ", " ", ""],
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
            )
            page_chunks = splitter.split_text(text)
            # 跨页时，将上一个页块的末尾尾巴合并过来，保证跨页语义完整
            if chunks and page_chunks:
                # 取上一个 chunk 的后 overlap 字符拼接到本页第一个 chunk
                tail = chunks[-1].text[-self.chunk_overlap:]
                page_chunks[0] = tail + page_chunks[0]

            for part in page_chunks:
                chunks.append(
                    Chunk(
                        text=part,
                        pdf_sha1=sha1,
                        page_index=page_num,  # 0-based
                        chunk_index=chunk_index,
                    )
                )
                chunk_index += 1

        return chunks

    def compute_sha1(self, pdf_path: Path) -> str:
        """从文件名提取 SHA1（PDF 已以 SHA1 命名）"""
        return pdf_path.stem
