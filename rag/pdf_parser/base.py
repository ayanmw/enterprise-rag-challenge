from abc import ABC, abstractmethod
from pathlib import Path

from rag.models import Chunk


class PdfParser(ABC):
    """PDF 解析器的抽象基类"""

    @abstractmethod
    def parse(self, pdf_path: Path) -> list[Chunk]:
        """解析单个 PDF 文件，返回带页码标记的 Chunk 列表"""
        ...

    @abstractmethod
    def compute_sha1(self, pdf_path: Path) -> str:
        """计算 PDF 文件的 SHA1 哈希"""
        ...
