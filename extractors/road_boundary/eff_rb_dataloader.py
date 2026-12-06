from typing import Tuple, Dict
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import cv2
from omegaconf import DictConfig

from extractor_engine.eff_logger import eff_logger
from extractor_engine.engine import EFF_AWSDataloader
from extractor_engine.structures import EFFExtractionMessage, SourcingStatus
from extractor_engine.utils.aws_utils import s3_file_exists, s3_open_image_file


def setup_rb_dataloader(job_config: DictConfig):
    """Setup the local dataloader for the extractor."""
    data_loader = EFF_RB_AWSDataloader(job_config)
    return data_loader


class EFF_RB_AWSDataloader(EFF_AWSDataloader):
    @staticmethod
    def add_padding_suffix(suffix: str, add_suffix: str) -> str:
        _suffix = suffix.split(".")
        _suffix = ".".join([_suffix[0] + add_suffix, _suffix[1]])
        return _suffix

    def _vpd_pc_data_preparation(self, context: Tuple[str, int, Dict]) -> Dict:
        tile_id, image_size, modal = context
        data_info = {
            "name": "vpd_pc",
            "type": "image",
            "status": False,
            "data": None,
            "prep_time": -1.0,
            "error": [],  # placeholder for future error handling
        }
        if not modal["enabled"]:
            return data_info

        tile_expand = self.C.tile_expand_width
        suffix = f"_pad{tile_expand}" if tile_expand > 0 else ""

        # VPD point cloud
        prep_start = time.time()
        if modal.get("s3Bucket", None) is not None and modal["s3Bucket"]:
            bucket = modal["s3Bucket"]
            vpd_pc_jpg_key = f"rb/campaign-{modal['campaignId']}/sfes_vpd_pc/{tile_id}_vpd{suffix}.jpg"  # noqa: E501, B950
            vpd_pc_png_key = f"rb/campaign-{modal['campaignId']}/sfes_vpd_pc/{tile_id}_vpd{suffix}.png"  # noqa: E501, B950
            vpd_pc_key = None

            if s3_file_exists(bucket, vpd_pc_jpg_key):
                vpd_pc_key = vpd_pc_jpg_key
            elif s3_file_exists(bucket, vpd_pc_png_key):
                vpd_pc_key = vpd_pc_png_key

            if vpd_pc_key is not None:
                data_info["data"] = s3_open_image_file(bucket, vpd_pc_key)
                data_info["status"] = True
            else:
                # Report missing data but not raising error
                data_info["error"].append(
                    f"Missing VPD PC data at {bucket}:{vpd_pc_jpg_key} or "
                    f"{bucket}:{vpd_pc_png_key}!"
                )
        else:
            _suffix = self.add_padding_suffix(
                self.C.input_data_suffix.vpd_pc, suffix
            )
            local_vpd_path = self.local_data_path / "sfes_vpd_pc"
            local_vpd_path.mkdir(parents=True, exist_ok=True)
            vpdpc_file = local_vpd_path / f"{tile_id}{_suffix}"
            if vpdpc_file.is_file():
                vpd_pc_mask = cv2.imread(str(vpdpc_file), -1)
                _, vpd_pc_mask = cv2.threshold(
                    vpd_pc_mask, 0.5, 1, cv2.THRESH_BINARY
                )
                data_info["data"] = vpd_pc_mask
                data_info["status"] = True
                vpdpc_file.unlink(missing_ok=True)  # remove after loading
            else:
                error_msg = (
                    f"VPD PC data not found for {tile_id} at {vpdpc_file}."
                )
                data_info["error"].append(error_msg)
                eff_logger.warning(error_msg)
        data_info["prep_time"] = time.time() - prep_start
        return data_info

    def _vpd_af_data_preparation(self, context: Tuple[str, int, Dict]) -> Dict:
        tile_id, image_size, modal = context
        data_info = {
            "name": "vpd_ft",
            "type": "image",
            "status": False,
            "data": None,
            "prep_time": -1.0,
            "error": [],  # placeholder for future error handling
        }
        if not modal["enabled"]:
            return data_info

        tile_expand = self.C.tile_expand_width
        suffix = f"_pad{tile_expand}" if tile_expand > 0 else ""

        # VPD aggregated/aligned features
        prep_start = time.time()
        if modal.get("s3Bucket", None) is not None and modal["s3Bucket"]:
            bucket = modal["s3Bucket"]
            vpd_ft_jpg_key = f"rb/campaign-{modal['campaignId']}/sfes_vpd_ft/{tile_id}_bmw{suffix}.jpg"  # noqa: E501, B950
            vpd_ft_png_key = f"rb/campaign-{modal['campaignId']}/sfes_vpd_ft/{tile_id}_bmw{suffix}.png"  # noqa: E501, B950
            vpd_ft_key = None
            if s3_file_exists(bucket, vpd_ft_jpg_key):
                vpd_ft_key = vpd_ft_jpg_key
            elif s3_file_exists(bucket, vpd_ft_png_key):
                vpd_ft_key = vpd_ft_png_key

            if vpd_ft_key is not None:
                data_info["data"] = s3_open_image_file(bucket, vpd_ft_key)
                data_info["status"] = True
            else:
                # Report missing data but not raising error
                data_info["error"].append(
                    f"Missing VPD FT data at {bucket}:{vpd_ft_jpg_key} or "
                    f"{bucket}:{vpd_ft_png_key}!"
                )
        else:
            _suffix = self.add_padding_suffix(
                self.C.input_data_suffix.vpd_ft, suffix
            )
            local_bmw_path = self.local_data_path / "sfes_vpd_ft"
            local_bmw_path.mkdir(parents=True, exist_ok=True)
            vpdft_file = local_bmw_path / f"{tile_id}{_suffix}"
            if vpdft_file.is_file():
                vpd_ft_mask = cv2.imread(str(vpdft_file), -1)
                _, vpd_ft_mask = cv2.threshold(
                    vpd_ft_mask, 0.5, 1, cv2.THRESH_BINARY
                )
                data_info["data"] = vpd_ft_mask
                data_info["status"] = True
                vpdft_file.unlink(missing_ok=True)  # remove after loading
            else:
                error_msg = (
                    "Tried loading data from VPD FT catalog but failed!"
                )
                data_info["error"].append(error_msg)
                eff_logger.warning(error_msg)
        data_info["prep_time"] = time.time() - prep_start
        return data_info

    def _vpd_map_data_preparation(
        self, context: Tuple[str, int, Dict]
    ) -> Dict:
        tile_id, image_size, modal = context
        data_info = {
            "name": "map_ft",
            "type": "image",
            "status": False,
            "data": None,
            "prep_time": -1.0,
            "error": [],  # placeholder for future error handling
        }
        if not modal["enabled"]:
            return data_info
        # TODO: placeholder for future implementation
        return data_info

    def _load_eff_data(self, context) -> Dict:
        data_info = {}
        tile_id, _, modal = context
        if modal["name"] == "OIS":
            # TODO: check imageryType == VEXCEL in modal
            data_info = self._ois_data_preparation(context)
        elif modal["name"] == "VPD_PC":
            data_info = self._vpd_pc_data_preparation(context)
        elif modal["name"] == "VPD_FT":
            data_info = self._vpd_af_data_preparation(context)
        elif modal["name"] == "MAP_FT":
            data_info = self._vpd_map_data_preparation(context)
        return data_info

    def load_eff_data(self, msg: EFFExtractionMessage) -> None:
        """Load and preprocess data."""
        image_size = (
            self.C.base_input_image_size + 2 * self.C.tile_expand_width
        )
        vpd_temp = np.zeros((image_size, image_size), dtype=np.uint8)
        vpd_data = {
            "vpd_pc": vpd_temp,
            "vpd_ft": vpd_temp,
            "map_ft": vpd_temp,
        }

        results = []
        if self.C.data_load_workers > 1:
            sources = []
            for src in msg.sources:
                sources.append((msg.tileid, image_size, src))

            with ThreadPoolExecutor(max_workers=4) as executor:
                future_to_source = {
                    executor.submit(self._load_eff_data, md): md
                    for md in sources
                }

                for future in as_completed(future_to_source):
                    md_inp = future_to_source[future]
                    name = md_inp[1]  # the context tuple
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        eff_logger.error(f"❌ {name} had exception: {exc}")
        else:
            for src in msg.sources:
                results.append(
                    self._load_eff_data((msg.tileid, image_size, src))
                )

        for data_info in results:
            if data_info["error"]:
                msg.error.append(
                    {data_info["name"].upper(): data_info["error"]}
                )
            if data_info["name"] == "ois":
                msg.input_data[data_info["name"]] = data_info["data"]
                msg.input_data["image"] = data_info["image"]  # for viz
            else:
                if data_info["data"] is not None:
                    vpd_data[data_info["name"]] = data_info["data"]

        # Stack VPD and Map data
        vpd = np.stack(tuple(vpd_data.values()), axis=0)
        msg.input_data.update({"vpd": vpd})
        for data_info in results:
            for it in msg.sources:
                if it["name"].lower() == data_info["name"]:
                    it["status"] = (
                        SourcingStatus.A
                        if data_info["status"]
                        else SourcingStatus.NA
                    )
                    it["status"] = it["status"].value
                    it["fetchTime"] = data_info["prep_time"]
                    break
        return
