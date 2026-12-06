"""EFF Data Loader."""
from typing import Union
import time
from abc import abstractmethod
from omegaconf import DictConfig

from extractor_engine.structures import DefaultExtractingMessage
from extractor_engine.eff_logger import eff_logger
from extractor_engine.utils.script_helper import create_dir


class DefaultDataLoader:
    def __init__(self, job_config: DictConfig) -> None:
        self.C = job_config

    @abstractmethod
    def __getitem__(self, item: int) -> Union[DefaultExtractingMessage, None]:
        pass


class QueueBaseDataLoader(DefaultDataLoader):
    def __init__(self, job_config: DictConfig) -> None:
        super().__init__(job_config)
        # setup
        create_dir(self.C.local_input_dir)
        create_dir(self.C.local_output_dir)

        self.cache = []

    def __iter__(self):
        return self

    @abstractmethod
    def load(self) -> list:
        """load next raw message from source"""

    @abstractmethod
    def preprocessing_message(self, msg) -> DefaultExtractingMessage:
        """preprocess raw message"""
        return msg

    def __reload_cache(self):
        wait_cycle = 0
        while not self.cache:
            messages = self.load()
            if len(messages) > 0:
                self.cache.extend(messages)
            else:
                if self.C.queue_wait_time <= 0 or (
                    self.C.max_hold_cycle >= 0
                    and wait_cycle >= self.C.max_hold_cycle
                ):
                    eff_logger.warning(
                        "Quit with no input data due to max message waiting "
                        "time exceeds %s second!",
                        self.C.queue_wait_time * wait_cycle,
                    )
                    break
                time.sleep(self.C.queue_wait_time)
                eff_logger.info(
                    "... waiting for next message%s", "." * (wait_cycle + 1)
                )
                wait_cycle += 1

        return

    def _next_cache(self):
        self.__reload_cache()
        if self.cache:
            return self.cache.pop(0)
        else:
            return None

    def __next__(self):
        cached_message = self._next_cache()
        if cached_message is not None:
            return self.preprocessing_message(cached_message)
        else:
            return None
