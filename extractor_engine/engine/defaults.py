"""EFF Extractor Prototypes."""

import os
from pathlib import Path
import time
from typing import Callable, List, Tuple, Union
import warnings
from abc import abstractmethod
from collections import defaultdict
from omegaconf import DictConfig

from extractor_engine.eff_logger import eff_logger, eff_memory
from extractor_engine.utils.script_helper import create_dir, empty_folder
from extractor_engine.utils import GeojsonSaver, Visualizer
from extractor_engine.utils.aws_helper import S3Finder
from extractor_engine.structures import (
    DefaultExtractingMessage,
    ImageProcessingError,
    ModelEmptyError,
)
from .data_loader import DefaultDataLoader

warnings.filterwarnings("ignore")


__all__ = [
    "DefaultExtractor",
    "DefaultModelLoader",
    "DefaultDataLoader",
    "DefaultExecutor",
]


def download_local_model_files(config: DictConfig) -> None:
    """Download model files from remote path to local directory."""
    model_info = config.remote_model_info
    local_model_path = Path(model_info.local_temp_path)
    if not local_model_path.is_file():
        local_dir = local_model_path.parent
        local_dir.mkdir(parents=True, exist_ok=True)
        bucket = config.aws.aws_s3_bucket
        s3_key = model_info.s3_object_key
        S3Finder(bucket).download_file(s3_key, model_info.local_temp_path)
        eff_logger.info(
            f"Downloading from s3 path {bucket}:{s3_key} to "
            f"{model_info.local_temp_path}"
        )


class DefaultModelLoader:
    def __init__(
        self,
        config: DictConfig,
        load_function_set: Union[Callable, List[Callable]],
    ) -> None:
        """Init model loader.

        Args:
            config: configuration dict.
            load_function_set:  load model method.
        """
        model_local_path = config.get("local_model_path", None)
        if model_local_path is None:
            try:
                download_local_model_files(config)
                model_local_path = config.remote_model_info.local_temp_path
            except Exception as e:
                eff_logger.error(
                    "Failed to download model files from remote path: %s",
                    str(e),
                )
                raise e

        if not isinstance(model_local_path, List):
            model_local_path = [model_local_path]
        assert (
            load_function_set is None
            or callable(load_function_set)
            or len(load_function_set) == len(model_local_path)
        )
        self.model_local_path = model_local_path
        self.load_function_set = load_function_set
        self.models = [None] * len(model_local_path)
        self.config = config  # extractor + data config only

    def __getitem__(self, item):
        if item >= self.__len__():
            return None

        if self.models[item] is None:
            load_function = (
                self.load_function_set
                if callable(self.load_function_set)
                else self.load_function_set[item]
            )
            self.models[item] = load_function(
                self.model_local_path[item], self.config
            )

        return self.models[item]

    def __len__(self):
        return len(self.model_local_path)


class DefaultFileMapper:
    """Map local file to upload information."""

    REAL_RESULTS = 0
    DEBUG_RESULTS = 1
    ERROR_RESULTS = 2

    def __init__(self, tileid, local_dir) -> None:
        # check and create
        create_dir(local_dir)
        self.tileid = tileid
        self.local_dir = local_dir
        self.map = []

    @property
    def map_filename_to_level(self) -> dict:
        return {
            self._local_filename(suffix): level for suffix, level in self.map
        }

    @property
    def map_detail_to_level(self) -> dict:
        return {
            (self.local_dir, self.tileid, suffix): level
            for suffix, level in self.map
        }

    def _local_filename(self, suffix):
        filename = self.tileid + suffix
        local_file = os.path.join(self.local_dir, filename)
        return local_file

    def append(self, suffix: str, level: int):
        """
        add a new mapping file
        Args:
            level:
            suffix:

        Returns: list of [suffix, level, groupid]

        """
        self.map.append([suffix, level])
        return self._local_filename(suffix)

    def __add__(self, other):
        self.map = self.map + other.map
        return self

    def __len__(self):
        return len(self.map)


class DefaultConnectorMapper:
    """Define mapper to list filenames that needed for levels (of connector).

    levels:
    DefaultConnectorMapper.REAL_RESULTS
    DefaultConnectorMapper.DEBUG_RESULTS
    DefaultConnectorMapper.ERROR_RESULTS
    """

    REAL_RESULTS = 0
    DEBUG_RESULTS = 1
    ERROR_RESULTS = 2

    def __init__(self, real_connector, debug_connector, error_connector=None):
        """
            map contains:
                (dir, tileid, suffix) : connector
        Args:
            real_connector:
            debug_connector:
            error_connector:
        """
        self.connectors = {
            DefaultConnectorMapper.REAL_RESULTS: real_connector,
            DefaultConnectorMapper.DEBUG_RESULTS: debug_connector,
            DefaultConnectorMapper.ERROR_RESULTS: error_connector,
        }
        self.map = {}
        self.leveld = defaultdict(list)

    @classmethod
    def from_deepsat_message(
        cls, message: DefaultExtractingMessage, res: object
    ):
        """

        Args:
            message:
            res: resource used to create connector from message

        Returns:

        """
        return cls(None, None)

    def merge_file_mapper(self, file_mapper: DefaultFileMapper):
        for filename, level in file_mapper.map_detail_to_level.items():
            if level not in self.connectors:
                eff_logger.warning(
                    "Level from default file mapper is not in range"
                )
            else:
                self.map.update({filename: self.connectors[level]})
                self.leveld[level].append(filename)

    def get_map_of_level(self, level) -> dict:
        """
            get a map of file_name -> conenctor
            by given level
        Args:
            level: DefaultConnectorMapper.REAL_RESULTS
                    DefaultConnectorMapper.DEBUG_RESULTS
                    DefaultConnectorMapper.ERROR_RESULTS

        Returns:

        """
        if level not in self.leveld:
            return {}
        else:
            return {fn: self.map[fn] for fn in self.leveld[level]}

    def clean(self):
        self.map = {}
        self.leveld = defaultdict(list)

    def __add__(self, other):
        if other:
            self.map.update(other)

    def __len__(self):
        return len(self.map)


class DefaultExtractor:
    """Define extractor prototype."""

    def __init__(
        self,
        configuration: DictConfig,
        model_loader: DefaultModelLoader,
    ) -> None:
        self.model_loader = model_loader
        self.C = configuration
        self.name = self.C.extractor_name
        eff_logger.info(f"EFF: setup extractor {self.name}")

    def load_models(self) -> None:
        if self.model_loader is not None:
            for i in range(len(self.model_loader)):
                m = self.model_loader[i]
                if m is None:
                    raise ModelEmptyError(
                        "model_error", "EFF: model cannot be None!"
                    )

    def run_inference(self, msg: DefaultExtractingMessage):
        st = time.time()
        msg = self.customized_inference(msg)
        eff_logger.info(
            f"{self.name} inference time: {time.time() - st:1.2f} s."
        )
        return msg

    def run_post_processing(self, msg: DefaultExtractingMessage):
        st = time.time()
        substances = self.customized_post_processing(msg)
        if substances:
            substances = [
                eff_feat for eff_feat in substances if eff_feat.is_valid
            ]
        eff_logger.info(
            "{} Post Processing finds {} features, takes {:1.2f} s".format(
                self.name, str(len(substances)), time.time() - st
            )
        )
        return substances

    def save_inference(
        self, substances: List, msg: DefaultExtractingMessage
    ) -> DefaultFileMapper:
        return self.customized_save_inference(substances, msg)

    def run(
        self, msg: DefaultExtractingMessage
    ) -> Tuple[list, DefaultExtractingMessage, DefaultFileMapper]:
        """Run inference and post processing."""
        st = time.time()
        eff_msg = self.run_inference(msg)
        substances = self.run_post_processing(eff_msg)
        mapper = self.save_inference(substances, eff_msg)
        eff_logger.info("All take %1.2f s" % (time.time() - st))

        return substances, eff_msg, mapper

    """interface"""

    @abstractmethod
    def customized_inference(
        self, msg: DefaultExtractingMessage
    ) -> DefaultExtractingMessage:
        return msg

    @abstractmethod
    def customized_post_processing(
        self, msg: DefaultExtractingMessage
    ) -> List:
        """Define customized post-processing method.

        Args:
            msg: include extra info for post processing.

        Returns:
            list of Substances
        """
        return []

    @abstractmethod
    def customized_save_inference(
        self, substances, msg: DefaultExtractingMessage, save_viz=True
    ) -> DefaultFileMapper:
        mapper = DefaultFileMapper(msg.tileid, self.C.local_output_dir)
        feature_geojson_path = mapper.append(
            self.C.feature_suffix, DefaultFileMapper.REAL_RESULTS
        )
        viz_local_path = mapper.append(
            self.C.viz_suffix, DefaultFileMapper.DEBUG_RESULTS
        )

        # create viz file content
        GeojsonSaver(substances).save_geojson(feature_geojson_path)

        # image viz
        if len(substances) > 0 and save_viz:
            image = msg.input_data["ois"]
            image_viz = Visualizer(image).draw_substances(substances)
            image_viz.save(viz_local_path)

        return mapper


class DefaultExecutor:
    """Prototype executor class."""

    def __init__(
        self,
        config: DictConfig,
        data_loader: DefaultDataLoader,
        extractors: dict,
    ):
        self.data_loader = data_loader
        self.extractors = extractors
        self.C = config
        eff_logger.info("=" * 15 + "EFF FEATURE EXTRACTION ENGINE" + "+" * 15)

    def process_single_msg(
        self, data: DefaultExtractingMessage
    ) -> DefaultFileMapper:
        global_mapper = None
        for extractor in self.extractors.values():
            try:
                _, _, mapper = extractor.run(data)
                if not global_mapper:
                    global_mapper = mapper
                else:
                    global_mapper += mapper

            except Exception as e:
                if self.C.debug:
                    eff_logger.info(
                        "extractor %s failed due to %s",
                        extractor.C.extractor_name,
                        str(e),
                    )
                else:
                    eff_logger.info(
                        "extractor %s failed due to %s",
                        extractor.C.extractor_name,
                        str(e),
                    )
        return global_mapper

    def get_connector_mapper(
        self, data: DefaultExtractingMessage
    ) -> DefaultConnectorMapper:
        return DefaultConnectorMapper.from_deepsat_message(data, None)

    def load_models(self):
        for extractor in self.extractors.values():
            eff_logger.info(f"Loading {extractor.C.extractor_name} model ...")
            extractor.load_models()

        eff_logger.info(
            "--------------------- Models Loaded-----------------------------"
        )

    def run(self):
        eff_logger.info(
            "--------------------- BEGIN LISTENING---------------------------"
        )

        no_data_count = 0
        for i, data in enumerate(self.data_loader):
            if data is None or not isinstance(data, DefaultExtractingMessage):
                no_data_count += 1
                if (
                    self.C.max_no_data_count > 0
                    and no_data_count >= self.C.max_no_data_count
                ):
                    return
                continue

            run_id = data.runid if "runid" in data else "N/A"
            tile_id = data.tileid if "tileid" in data else "N/A"
            tile_start = time.time()
            tile_status = "SUCCESS"
            input_source_failure = False
            try:
                # check cms filtering
                if "filtered_skip" in data and data.filtered_skip:
                    tile_status = "FILTERED_SKIP"
                    self.post_processing_skipped_msg(data, status=tile_status)
                else:
                    # ! EFF require ois image data for successful processing
                    for src in data.sources:
                        if (
                            src["name"] == "OIS"
                            and src["status"] != "AVAILABLE"
                        ):
                            input_source_failure = True
                            raise ImageProcessingError(
                                "image_error", "OIS image source failure!"
                            )

                    # splunk log start processing
                    eff_logger.info(
                        "Start processing message..., progress in pod: "
                        f"{i + 1}, runid={run_id}"
                    )
                    self.process_single_msg(data)
                    self.postprocess_plain_success_msg(data)

                    # success processing time
                    duration = time.time() - tile_start
                    eff_logger.info(
                        "module=Inference and Postprocessing duration = %.3f seconds",
                        duration,
                    )

            except Exception as ex:

                if input_source_failure:
                    tile_status = "INPUT_SOURCE_FAILURE"
                else:
                    tile_status = "FAILURE"

                error_msg = f"{tile_status}:{ex}"
                data.error.append({"EXECUTOR": error_msg})
                eff_logger.error(error_msg)
                self.post_processing_failed_msg(ex, data, tile_status)

            finally:
                if self.C.debug:
                    eff_logger.info(f"{tile_id}: Debug model will quit now")
                    self.to_splunk_logging()
                    return

            self.finalize_batch(data)

            # final log
            overall_time = time.time() - tile_start
            eff_logger.info(
                "Model inference time: %.3f seconds tile status is %s",
                overall_time,
                tile_status,
            )
            self.to_splunk_logging()
        eff_logger.info("Finalize Extractor...")
        self.finalize()

    def post_processing_msg(
        self, mapper: DefaultConnectorMapper, msg
    ) -> DefaultConnectorMapper:
        pass

    def postprocess_plain_success_msg(self, msg):
        pass

    def post_processing_skipped_msg(self, data, status="FILTERED_SKIP"):
        eff_logger.info("message is skipped due to external source filtering!")

    def post_processing_failed_msg(
        self, exp: Exception, msg, status="FAILURE"
    ):
        eff_logger.info(
            f"failure status: {status}."
            f"The failed messages {msg.tileid} are not processed!!!"
            f"Error message: {exp}"
        )
        msg.error.append({"EXECUTOR": f"{status}:{exp}"})

    def clean_local_cache(self):
        empty_folder(self.C.local_output_dir)
        empty_folder(self.C.local_input_dir)

    def finalize(self):
        eff_logger.info("END")
        self.to_splunk_logging()

    def finalize_batch(self, data):
        pass

    def to_splunk_logging(self) -> None:
        if eff_memory is not None:
            eff_logger.info(eff_memory.get_logs())
            eff_memory.clear_logs()
