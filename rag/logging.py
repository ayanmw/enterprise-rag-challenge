"""RAG 日志模块

文件日志 (rag.debug.log): 最详细，所有 debug+ 级别，含时间戳/文件/行号/category
控制台日志: info 及以上，简洁输出，不滚屏
"""
import logging
import sys
from datetime import datetime
from pathlib import Path


def setup_logging(
    log_file: str = "rag.debug.log",
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
) -> logging.Logger:
    """配置根日志记录器，返回 'rag' logger"""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    # 文件 handler：最详细
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
    fh.setLevel(file_level)
    fh.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] %(filename)s:%(lineno)d - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    # 控制台 handler：简洁
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(console_level)
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

    root.addHandler(fh)
    root.addHandler(ch)

    return logging.getLogger("rag")


def get_logger(name: str) -> logging.Logger:
    """获取子 logger（按模块名）"""
    return logging.getLogger(f"rag.{name}")


def rename_log(log_file: str = "rag.debug.log", prefix: str = "") -> str:
    """重命名日志文件，带上日期和阶段前缀

    例: rag.debug.log → rag.debug.round1_index_20260519.log
    """
    log_path = Path(log_file)
    if not log_path.exists():
        return log_file
    date_str = datetime.now().strftime("%Y%m%d")
    new_name = f"rag.debug.{prefix}{date_str}.log".rstrip(".")
    new_path = log_path.with_name(new_name)
    log_path.rename(new_path)
    return str(new_path)
