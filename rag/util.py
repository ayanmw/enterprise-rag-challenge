"""使用 logging + time 的工具函数"""
import time
from contextlib import contextmanager
from typing import Any

from rag.logging import get_logger


log = get_logger("util")


@contextmanager
def timer(description: str, logger: Any = None):
    """计时上下文管理器

    Usage:
        with timer("构建索引"):
            ...
    """
    if logger is None:
        logger = log
    t0 = time.time()
    logger.info("开始: %s", description)
    try:
        yield
    finally:
        elapsed = time.time() - t0
        logger.info("完成: %s (%.1fs)", description, elapsed)
