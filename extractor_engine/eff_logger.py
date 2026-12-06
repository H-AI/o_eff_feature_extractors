"""EFF logging helpers."""
import sys
import os
import logging
from typing import Tuple, Union
import colorlog
import time
from pathlib import Path
from dotenv import load_dotenv


class MemoryHandler(logging.Handler):
    """EFF logging handler to store logs in memory."""

    def __init__(self, capacity=1000):
        super().__init__()
        self.capacity = capacity
        self.buffer = []

    def emit(self, record):
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(self.format(record))

    def get_logs(self) -> str:
        return "\n".join(self.buffer)

    def clear_logs(self):
        self.buffer = []


def setup_memory_logging(
    log_name: str = "EFF",
    log_level: Union[str, int] = logging.INFO,
) -> Tuple[logging.Logger, MemoryHandler]:
    logger = logging.getLogger(log_name)
    if isinstance(log_level, str):
        log_level = log_level.upper()
        if hasattr(logging, log_level):
            log_level = getattr(logging, log_level)
        else:
            raise ValueError(f"Invalid log level: {log_level}")

    # Set up memory handler
    memory_handler = MemoryHandler(capacity=1000)
    memory_handler.setFormatter(
        colorlog.ColoredFormatter(
            "%(name)s: %(white)s%(asctime)s%(reset)s | %(log_color)s%(levelname)s%(reset)s | %(blue)s%(filename)s:%(lineno)s%(reset)s | %(process)d >>> %(log_color)s%(message)s%(reset)s",  # noqa: E501, B950
            datefmt="%Y-%m-%dT%H:%M:%SZ",
            log_colors={
                "DEBUG": "cyan",
                "INFO": "green",
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "bold_red",
            },
        )
    )
    logger.addHandler(memory_handler)
    logger.setLevel(log_level)

    return logger, memory_handler


def setup_local_logging(
    log_name: str = "EFF",
    log_file: str = "logs/eff_run.log",
    log_level: Union[str, int] = logging.INFO,
) -> logging.Logger:
    logger = logging.getLogger(log_name)
    if isinstance(log_level, str):
        log_level = log_level.upper()
        if hasattr(logging, log_level):
            log_level = getattr(logging, log_level)
        else:
            raise ValueError(f"Invalid log level: {log_level}")

    # stdout handler with color
    stdout = colorlog.StreamHandler(stream=sys.stdout)
    fmt = colorlog.ColoredFormatter(
        "%(name)s: %(white)s%(asctime)s%(reset)s | %(log_color)s%(levelname)s%(reset)s | %(blue)s%(filename)s:%(lineno)s%(reset)s | %(process)d >>> %(log_color)s%(message)s%(reset)s"  # noqa: E501, B950
    )
    stdout.setFormatter(fmt)
    logger.addHandler(stdout)
    logger.setLevel(log_level)

    # Add date and time suffix to log_file
    log_dir = Path(log_file).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    base, ext = os.path.splitext(log_file)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = f"{base}_{timestamp}{ext}"

    file_handler = logging.FileHandler(log_file, mode="a")
    file_handler.setLevel(log_level)
    formatter = logging.Formatter(
        "%(name)s: %(asctime)s | %(levelname)s | %(filename)s:%(lineno)s | %(process)d >>> %(message)s"  # noqa: E501, B950
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def define_eff_logger():
    """Define the EFF logger based on the environment."""
    load_dotenv()
    eff_env = os.getenv("EFF_ENV", "").lower()
    if eff_env == "dev":
        print("Using local development logging setup.")
        return (
            setup_local_logging(log_name="EFF_DEV", log_level=logging.DEBUG),
            None,
        )
    else:
        print("Using production logging setup.")
        return setup_memory_logging(
            log_name="EFF_PROD", log_level=logging.INFO
        )


# Define the EFF logger based on the environment
eff_logger, eff_memory = define_eff_logger()
