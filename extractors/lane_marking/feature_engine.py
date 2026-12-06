from typing import List
from pathlib import Path
import os
import time
import json

from omegaconf import DictConfig, OmegaConf
import cv2
import numpy as np
import torch

from extractor_engine.structures import DefaultExtractingMessage
from extractor_engine.engine import (
    DefaultModelLoader,
    DefaultExtractor,
    DefaultFileMapper,
)
from extractor_engine.utils.aws_utils import s3_upload_file
from extractor_engine.eff_logger import eff_logger

from .eff_lm_utils import (
    load_engine_metadata,
    validate_engine_request,
)
from .eff_lane_model import load_model_spec
from .sample_preprocessing import clone_spec_with_image_size
from .utils_trt import TensorRTRasterPostprocessModel, TensorRTProductInference
from .vendor import eff_lm_post_process_tile, eff_lm_pp_data_to_feature

__all__ = ["LaneMarkingExtractor", "setup_lm_extractor"]


GEOMETRY_PALETTE_BGR = {
    1: (0, 255, 255),
    2: (0, 255, 0),
    3: (50, 90, 168),
    4: (255, 255, 0),
}
VPD_PALETTE_BGR = {
    0: (0, 255, 0),
    1: (0, 255, 255),
    2: (255, 0, 255),
}
COLOR_ATTR_PALETTE_BGR = {
    1: (255, 255, 255),
    2: (0, 255, 255),
}


def render_geometry_overlay(
    image_bgr: np.ndarray,
    geo_probs: np.ndarray,
    min_conf: float,
) -> np.ndarray:
    overlay = image_bgr.copy()
    geo_mask = geo_probs > min_conf
    for class_id, color in GEOMETRY_PALETTE_BGR.items():
        overlay[geo_mask[class_id]] = color
    return overlay


def render_color_overlay(
    image_bgr: np.ndarray,
    color_probs: np.ndarray,
    min_conf: float,
) -> np.ndarray:
    overlay = image_bgr.copy()
    color_mask = color_probs > min_conf
    for class_id, color in COLOR_ATTR_PALETTE_BGR.items():
        overlay[color_mask[class_id]] = color
    return overlay


def render_vpd_overlay(
    image_bgr: np.ndarray,
    vpd_points: np.ndarray,
) -> np.ndarray:
    overlay = image_bgr.copy()
    for point in vpd_points:
        if not np.isfinite(point).all():
            continue
        x_coord, y_coord, _, class_id = point.astype(np.int32)
        color = VPD_PALETTE_BGR.get(int(class_id))
        if color is None:
            continue
        if 0 <= y_coord < overlay.shape[0] and 0 <= x_coord < overlay.shape[1]:
            overlay[y_coord, x_coord] = color
    return overlay


def setup_lm_extractor(config: DictConfig) -> DefaultExtractor:
    model_loader = DefaultModelLoader(config, load_eff_lm_model)
    return LaneMarkingExtractor(config, model_loader)


def load_eff_lm_model(
    model_path: str,
    config: DictConfig,
) -> TensorRTProductInference:
    device = config.device if config is not None else "cuda:0"
    if not ("cuda" in device and torch.cuda.is_available()):
        raise SystemExit("TensorRT inference requires a CUDA device.")
    use_device = torch.device(device)
    image_size = config.base_input_image_size + 2 * config.tile_expand_width
    model_path = Path(model_path)
    if model_path.suffix == ".zip":
        import zipfile

        with zipfile.ZipFile(model_path, "r") as zip_ref:
            extract_dir = model_path.parent / model_path.stem
            zip_ref.extractall(extract_dir)
            model_path = extract_dir / "model_fp32_multi.trt"
            eff_logger.info(f"Extracted model to: {model_path}")

    engine_metadata = load_engine_metadata(model_path)
    validate_engine_request(model_path, engine_metadata, image_size)

    spec_path = Path(__file__).resolve().parent / "eff_lm_semseg_v1.json"
    base_spec = load_model_spec(str(spec_path))
    if image_size not in [1408, 1280]:
        raise ValueError(
            f"Invalid image size {image_size}. "
            "Supported sizes are 1408 and 1280."
        )
    runtime_spec = clone_spec_with_image_size(
        base_spec,
        (image_size, image_size),
    )
    model = TensorRTRasterPostprocessModel(runtime_spec)
    model.to(use_device)
    model.eval()
    runner = TensorRTProductInference(model_path, model, use_device)
    return runner


class LaneMarkingExtractor(DefaultExtractor):
    def customized_inference(
        self, msg: DefaultExtractingMessage
    ) -> DefaultExtractingMessage:

        model = self.model_loader[0]
        device = model.device
        image = msg.input_data["ois"]  # normalized image input
        image = np.expand_dims(image.transpose(2, 0, 1), axis=0)
        image = torch.from_numpy(image).to(device)
        vpd = msg.input_data["vpd"].to(device)

        start_time = time.time()
        with torch.no_grad():
            pred = model.predict(image, vpd)

        geo_probs = pred["geo"][0].detach().cpu().numpy()
        color_probs = pred["color"][0].detach().cpu().numpy()
        inference_time = time.time() - start_time

        msg.geo_probs = geo_probs
        msg.color_probs = color_probs
        msg.inference_time = inference_time

        return msg

    def run_post_processing(self, msg: DefaultExtractingMessage):
        st = time.time()
        pp_data_dict = eff_lm_post_process_tile(
            lm_geo_pred=msg.geo_probs,
            lm_color_pred=msg.color_probs,
            conf_thresh=self.C.min_conf,
        )
        features = eff_lm_pp_data_to_feature(
            tile_id=msg.tileid, pp_data=pp_data_dict
        )
        eff_logger.info(
            "{} Post Processing finds {} features, takes {:1.2f} s".format(
                self.name, str(len(features)), time.time() - st
            )
        )
        return features

    def customized_save_inference(
        self, substances: List, msg: DefaultExtractingMessage
    ) -> DefaultFileMapper:

        out_s3_bucket = msg.feature_output_bucket
        out_s3_key = msg.feature_output_prefix
        if out_s3_bucket is None:
            out_s3_bucket = self.C.aws.aws_s3_bucket
        if out_s3_key is None:
            out_s3_key = self.C.aws.aws_s3_pred_prefix

        if substances:
            geojson = {"type": "FeatureCollection", "features": substances}
            out_json = Path(self.C.local_output_dir) / f"{msg.tileid}{self.C.feature_suffix}"
            with open(out_json, "w") as f:
                json.dump(geojson, f)
            if out_json.is_file():
                if out_s3_key is not None:
                    s3_upload_file(
                        out_s3_bucket,
                        str(out_json),
                        os.path.join(out_s3_key, out_json.name),
                    )
                if not self.C.keep_local_copy:
                    os.remove(out_json)

        if self.C.keep_local_copy:
            tileim = msg.input_data["image"].copy()  # demo image
            vpd_points = msg.input_data["vpd"][0].cpu().numpy()
            vpd_overlay = render_vpd_overlay(tileim, vpd_points)
            geo_overlay = render_geometry_overlay(
                tileim,
                msg.geo_probs,
                min_conf=self.C.min_conf,
            )
            color_overlay = render_color_overlay(
                tileim,
                msg.color_probs,
                min_conf=self.C.min_conf,
            )

            # Crop to original size of having input expanding
            if msg.tile_expand_width > 0:
                w = msg.tile_expand_width
                vpd_overlay = vpd_overlay[w:-w, w:-w]
                geo_overlay = geo_overlay[w:-w, w:-w]
                color_overlay = color_overlay[w:-w, w:-w]

            lm_geo_demo_file = (
                Path(self.C.local_output_dir) / f"{msg.tileid}_geo.png"
            )
            lm_color_demo_file = (
                Path(self.C.local_output_dir) / f"{msg.tileid}_color.png"
            )
            lm_vpd_demo_file = (
                Path(self.C.local_output_dir) / f"{msg.tileid}_lm_vpd.png"
            )
            cv2.imwrite(lm_geo_demo_file, geo_overlay)
            cv2.imwrite(lm_color_demo_file, color_overlay)
            cv2.imwrite(lm_vpd_demo_file, vpd_overlay)

        # execution summary
        mapper = DefaultFileMapper(msg.tileid, self.C.local_output_dir)
        summary_json = mapper.append(
            self.C.execution_summary_suffix, DefaultFileMapper.DEBUG_RESULTS
        )
        with open(summary_json, "w") as of:
            if isinstance(msg.s3_msg_content, DictConfig):
                msg.s3_msg_content = OmegaConf.to_container(msg.s3_msg_content)
            json.dump(msg.s3_msg_content, of, indent=4)
        if Path(summary_json).is_file():
            if out_s3_key is not None:
                uploadkey = os.path.join(out_s3_key, Path(summary_json).name)
                s3_upload_file(
                    out_s3_bucket, summary_json, uploadkey
                )
            if not self.C.keep_local_copy:
                os.remove(summary_json)

        return mapper
