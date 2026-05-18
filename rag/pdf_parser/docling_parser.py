import hashlib
from pathlib import Path

from docling.document_converter import DocumentConverter

from rag.models import Chunk
from rag.pdf_parser.base import PdfParser


class DoclingParser(PdfParser):
    """基于 Docling 的 PDF 解析器（支持表格提取和布局分析）"""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.converter = DocumentConverter()

    def parse(self, pdf_path: Path) -> list[Chunk]:
        """使用 Docling 解析 PDF，提取文本和页码元数据"""
        sha1 = self.compute_sha1(pdf_path)
        result = self.converter.convert(str(pdf_path))
        doc = result.document

        chunks: list[Chunk] = []
        chunk_index = 0

        # 遍历文档所有文本元素
        for element in doc.iterate_items():
            text = self._extract_text_from_element(element)
            if not text:
                continue

            # 从 provenance 元数据获取页码
            page_num = 0
            if hasattr(element, "prov") and element.prov:
                page_num = getattr(element.prov, "page", 0)

            chunks.append(
                Chunk(
                    text=text,
                    pdf_sha1=sha1,
                    page_index=page_num,  # 0-based
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

        return chunks

    def _extract_text_from_element(self, element) -> str:
        """从 Docling 元素中提取文本"""
        if hasattr(element, "text"):
            return element.text
        if hasattr(element, "records"):
            # 表格元素，转为制表符分隔
            lines = []
            for record in element.records:
                lines.append("\t".join(str(cell) for cell in record))
            return "\n".join(lines)
        return ""

    def compute_sha1(self, pdf_path: Path) -> str:
        """从文件名提取 SHA1"""
        return pdf_path.stem
