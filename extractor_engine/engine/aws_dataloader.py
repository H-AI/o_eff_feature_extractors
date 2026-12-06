from pathlib import Path
from typing import Dict, List, Tuple, Union
import json
import time
from omegaconf import DictConfig, OmegaConf
import boto3
import cv2
import numpy as np

from extractor_engine.eff_logger import eff_logger
from .data_loader import QueueBaseDataLoader
from ..utils.script_helper import create_dir
from ..structures import EFFExtractionMessage, SourcingStatus
from ..utils.vexcel_utils import get_vexcel_tile_image
from ..utils.data_utils import imnormalize


def get_aws_configurations(aws_config: DictConfig):
    aws_region = aws_config["aws_region"]
    aws_account_id = str(aws_config["aws_accountID"])
    aws_input_queue_name = aws_config["input_queue_name"]
    aws_output_topic_name = aws_config["output_topic_name"]

    sqs = boto3.resource("sqs", region_name=aws_region)
    s3 = boto3.resource("s3", region_name=aws_region)
    sns = boto3.resource("sns", region_name=aws_region)

    eff_logger.info("aws_region = %s", aws_region)
    eff_logger.info("aws_accountID = %s", aws_account_id)
    eff_logger.info("input_queue_name = %s", aws_input_queue_name)
    eff_logger.info("output_topic_name = %s", aws_output_topic_name)
    eff_logger.info("--------------------------------------------------")

    input_queue = sqs.get_queue_by_name(QueueName=aws_input_queue_name)
    output_topic_arn = (
        "arn:aws:sns:"
        + aws_region
        + ":"
        + aws_account_id
        + ":"
        + aws_output_topic_name
    )
    output_topic = sns.Topic(output_topic_arn)

    return s3, input_queue, output_topic


class AWSDataloader(QueueBaseDataLoader):
    def __init__(self, job_config: DictConfig) -> None:
        super().__init__(job_config)
        if self.C.get("input_message_method", "queue") == "queue":
            (
                self.s3,
                self.input_queue,
                self.output_topic,
            ) = get_aws_configurations(self.C.aws)
        else:  # support local data loading test w/o sqs
            self.s3 = None
            self.input_queue = None
            self.output_topic = None

        # setup
        create_dir(self.C.local_input_dir)
        create_dir(self.C.local_output_dir)
        self.local_data_path = Path(self.C.local_input_dir)
        self.nrm_mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.nrm_std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def load(self) -> List[dict]:
        data_entries = []
        if self.C.get("input_message_method", "queue") == "queue":
            messages = self.input_queue.receive_messages(MaxNumberOfMessages=1)
            for msg in messages:
                data_entries.append(json.loads(msg.body))
                msg.delete()
        else:  # ingest method, used for testing only
            for item in self.C.test_input_messages:
                data_entries.append(item)
            self.C.test_input_messages.clear()  # use manual data only once
        return data_entries


class EFF_AWSDataloader(AWSDataloader):
    def _customized_pre_processing(
        self, msg: EFFExtractionMessage
    ) -> EFFExtractionMessage:
        # Placeholder for any customized pre-processing
        return msg

    def _ois_data_preparation(self, context: Tuple) -> Dict:
        tile_id, _, msg = context

        # load OIS image data
        prep_start = time.time()
        data_info = {
            "name": "ois",
            "type": "image",
            "status": False,
            "image": None,
            "data": None,
            "prep_time": -1.0,
            "error": [],  # placeholder for future error handling
        }
        _suffix = (
            f"_pad{self.C.tile_expand_width}"
            if self.C.tile_expand_width > 0
            else ""
        )
        local_imdir = self.local_data_path / "images"
        local_imdir.mkdir(parents=True, exist_ok=True)
        local_imfile = (
            local_imdir
            / f"{tile_id}{_suffix}{self.C.input_data_suffix.ois}"
        )

        if not local_imfile.is_file():
            context = (
                tile_id,
                msg["url"],
                local_imdir,
                self.C.base_input_image_size,
                self.C.tile_expand_width,
                self.C.ois_max_retries,
                self.C.ois_wait_seconds,
            )
            exception = get_vexcel_tile_image(context)
            if exception is not None:
                data_info["error"].append(str(exception))

        if local_imfile.is_file():
            image_data = cv2.imread(str(local_imfile))
            image_size = (
                self.C.base_input_image_size + 2 * self.C.tile_expand_width
            )
            expected_image_shape = (image_size, image_size, 3)
            if expected_image_shape == np.shape(image_data):
                data_info["status"] = True
                data_info["image"] = image_data
            else:
                error_msg = (
                    f"For tile {tile_id}, input image shape "
                    f"{np.shape(image_data)} is different from configuration "
                    f"image shape {expected_image_shape}!"
                )
                data_info["error"].append(error_msg)
                eff_logger.error(error_msg)
            local_imfile.unlink(missing_ok=True)  # remove after loading
        else:
            error_msg = (
                f"Tile-{tile_id}'s image file {local_imfile} does not exist!"
            )
            data_info["error"].append(error_msg)
            eff_logger.error(error_msg)
        data_info["prep_time"] = time.time() - prep_start

        # Image data normalization
        if data_info["status"]:
            data_info["data"] = imnormalize(
                data_info["image"], self.nrm_mean, self.nrm_std
            )
        return data_info

    def load_eff_data(self, msg: EFFExtractionMessage) -> None:
        """Load and preprocess data."""
        src = {"name": "OIS", "url": "", "tile_id": ""}
        for it in msg.sources:
            if it["name"] == "OIS":
                assert (
                    it["imageryType"] == "VEXCEL"
                ), f"Unsupported imageryType: {it['imageryType']}"
                src = it
                break
        data_info = self._ois_data_preparation((msg.tileid, None, src))
        msg.input_data[data_info["name"]] = data_info["data"]
        msg.input_data["image"] = data_info["image"]  # keep for viz
        for it in msg.sources:
            if it["name"] == "OIS":
                it["status"] = (
                    SourcingStatus.A
                    if data_info["status"]
                    else SourcingStatus.NA
                )
                it["status"] = it["status"].value
                it["fetchTime"] = data_info["prep_time"]
                break
        if data_info["error"]:
            msg.error.append({data_info["name"].upper(): data_info["error"]})
        return

    def preprocessing_message(
        self, content: Dict
    ) -> Union[EFFExtractionMessage, None]:
        """Download resources and prepare the input message object."""
        msg = EFFExtractionMessage(
            tile_id=content["tileId"],
            sources=content["sources"],
            input_data={"ois": False},
            runid=content["runId"],
            feature_type=content["featureType"],
            feature_subtype=content["featureSubType"],
            feature_output_layer=content["featureFileOutputPath"],
            viz_output_layer=content["featureVizOutputPath"],
            feature_output_bucket=content["OutputS3Bucket"],
            feature_output_prefix=content["OutputS3Prefix"],
            s3_msg_content=content,
            error=[],
        )

        str_time = time.time()
        self.load_eff_data(msg)
        eff_logger.info(
            "Data loading time: %.2f seconds.", time.time() - str_time
        )

        msg = self._customized_pre_processing(msg)
        msg.add_unseen_from_dictionary(OmegaConf.to_object(self.C))

        # TODO: if not successful, insert content back to self.cache.

        return msg
