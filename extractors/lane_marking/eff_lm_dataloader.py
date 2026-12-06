from typing import Tuple, Dict
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from omegaconf import DictConfig
import torch

from extractor_engine.eff_logger import eff_logger
from extractor_engine.engine import EFF_AWSDataloader
from extractor_engine.structures import EFFExtractionMessage, SourcingStatus
from extractor_engine.utils.aws_utils import s3_file_exists, s3_download_file

from .sample_preprocessing import load_vpd_points
from .eff_lane_model import pad_point_cloud_batch


def setup_lm_dataloader(job_config: DictConfig):
    """Setup the local dataloader for the extractor."""
    data_loader = EFF_LM_RB_AWSDataloader(job_config)
    return data_loader


class EFF_LM_RB_AWSDataloader(EFF_AWSDataloader):
    """Dataloader for EFF Lane Marking and Road Boundary data loading."""

    @staticmethod
    def add_padding_suffix(suffix: str, add_suffix: str) -> str:
        _suffix = suffix.split(".")
        _suffix = ".".join([_suffix[0] + add_suffix, _suffix[1]])
        return _suffix

    def _vpd_pc_data_preparation(self, context: Tuple[str, int, Dict]) -> Dict:
        tile_id, _, modal = context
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
        _suffix = self.add_padding_suffix(
            self.C.input_data_suffix.vpd_pc, suffix
        )
        local_vpd_path = self.local_data_path / "sfes_vpd_pc"
        local_vpd_path.mkdir(parents=True, exist_ok=True)
        vpdpc_npz = local_vpd_path / f"{tile_id}{_suffix}"

        if not vpdpc_npz.is_file():
            bucket = modal["s3Bucket"]
            s3_prefix = modal["s3Prefix"]
            if not s3_prefix.endswith("/"):
                s3_prefix += "/"
            if bucket is not None and bucket != "":
                vpd_pc_key = f"{s3_prefix}{tile_id}_vpd_pc.npz"
                if s3_file_exists(bucket, vpd_pc_key):
                    s3_download_file(bucket, vpd_pc_key, str(vpdpc_npz))

        if vpdpc_npz.is_file():
            vpd_rb_mask, vpd_points = load_vpd_points(
                vpd_source=vpdpc_npz,
                tile_id=tile_id,
                padding=tile_expand,
            )
            vpd_tensor = pad_point_cloud_batch([vpd_points])
            data_info["data"] = {"rb": vpd_rb_mask, "lm": vpd_tensor}
            data_info["status"] = True
            vpdpc_npz.unlink(missing_ok=True)  # remove after loading
        else:
            error_msg = f"No VPD PC data available for {tile_id}!"
            data_info["error"].append(error_msg)
            data_info["data"] = {"rb": np.zeros((1408, 1408), dtype=np.uint8), "lm": torch.zeros((1, 0, 4), dtype=torch.float32)}
            eff_logger.warning(error_msg)
        data_info["prep_time"] = time.time() - prep_start
        return data_info

    def _vpd_af_data_preparation(self, context: Tuple[str, int, Dict]) -> Dict:
        tile_id, _, modal = context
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
        _suffix = self.add_padding_suffix(
            self.C.input_data_suffix.vpd_ft, suffix
        )
        local_bmw_path = self.local_data_path / "sfes_vpd_ft"
        local_bmw_path.mkdir(parents=True, exist_ok=True)
        vpdft_file = local_bmw_path / f"{tile_id}{_suffix}"

        if not vpdft_file.is_file():
            bucket = modal["s3Bucket"]
            s3_prefix = modal["s3Prefix"]
            if not s3_prefix.endswith("/"):
                s3_prefix += "/"
            vpd_ft_jpg_key = f"{s3_prefix}{tile_id}_bmw{suffix}.jpg"
            vpd_ft_png_key = f"{s3_prefix}{tile_id}_bmw{suffix}.png"
            vpd_ft_key = None
            if s3_file_exists(bucket, vpd_ft_png_key):
                vpd_ft_key = vpd_ft_png_key
            elif s3_file_exists(bucket, vpd_ft_jpg_key):
                vpd_ft_key = vpd_ft_jpg_key

            if vpd_ft_key is not None:
                s3_download_file(bucket, vpd_ft_key, str(vpdft_file))

        if vpdft_file.is_file():
            vpd_ft_mask = cv2.imread(str(vpdft_file), -1)
            _, vpd_ft_mask = cv2.threshold(
                vpd_ft_mask, 0.5, 1, cv2.THRESH_BINARY
            )
            data_info["data"] = vpd_ft_mask
            data_info["status"] = True
            vpdft_file.unlink(missing_ok=True)  # remove after loading
        else:
            error_msg = "VPD FT data not available!"
            data_info["data"] = np.zeros((1408, 1408), dtype=np.uint8)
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
        _, _, modal = context
        if modal["name"] == "OIS":
            assert (
                modal["imageryType"] == "VEXCEL"
            ), f"Unsupported imageryType: {modal['imageryType']}"
            data_info = self._ois_data_preparation(context)
        elif modal["name"] == "VPD_PC":
            data_info = self._vpd_pc_data_preparation(context)
        elif modal["name"] == "VPD_FT":
            data_info = self._vpd_af_data_preparation(context)
        elif modal["name"] == "MAP_FT":
            data_info = self._vpd_map_data_preparation(context)
        else:
            raise ValueError(f"Unknown modal name: {modal['name']}")
        return data_info

    def load_eff_data(self, msg: EFFExtractionMessage) -> None:
        """Load and preprocess data."""
        image_size = (
            self.C.base_input_image_size + 2 * self.C.tile_expand_width
        )
        vpd_temp = np.zeros((image_size, image_size), dtype=np.uint8)
        vpd_rb_data = {
            "vpd_pc": vpd_temp,
            "vpd_ft": vpd_temp,
            "map_ft": vpd_temp,
        }
        # set to empty tensor if no VPD data is available
        vpd_lm_data = pad_point_cloud_batch([np.empty((0, 4))])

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
            elif data_info["name"] == "vpd_pc":
                vpd_lm_data = data_info["data"]["lm"]
                vpd_rb_data["vpd_pc"] = data_info["data"]["rb"]
            elif data_info["name"] == "vpd_ft":
                vpd_rb_data["vpd_ft"] = data_info["data"]

        # Stack VPD and Map data
        vpd_rb = np.stack(tuple(vpd_rb_data.values()), axis=0)
        msg.input_data.update({"vpd": vpd_lm_data, "vpd_rb": vpd_rb})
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
