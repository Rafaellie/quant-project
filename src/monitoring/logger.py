"""
Setup logging terstruktur dengan loguru.
Output: console (warna) + file (rotasi, retention).
"""

from __future__ import annotations

from pathlib import Path
from loguru import logger


def setup_logging(
    level: str = "INFO",
    log_file: str | Path = "logs/app.log",
    rotation: str = "10 MB",
    retention: str = "30 days",
    fmt: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}",
) -> None:
    """Konfigurasi loguru: hapus handler default, tambahkan console + file."""
    logger.remove()

    # Console handler dengan warna
    logger.add(
        sink=lambda msg: print(msg, end=""),
        level=level,
        format=fmt,
        colorize=True,
        enqueue=True,
    )

    # File handler dengan rotasi
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            sink=str(log_path),
            level=level,
            format=fmt,
            rotation=rotation,
            retention=retention,
            enqueue=True,
            backtrace=True,
            diagnose=True,
        )


def get_logger(name: str = "quant"):
    """Return logger instance (loguru sudah global, helper untuk konsistensi)."""
    return logger.bind(name=name)