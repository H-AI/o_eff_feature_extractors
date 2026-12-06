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
from extractor_engine.utils import Visualizer, GeojsonSaver
from extractor_engine.engine import (
    DefaultModelLoader,
    DefaultExtractor,
    DefaultFileMapper,
)
from extractor_engine.utils.aws_utils import s3_upload_file
from .pp_api import rb_mask_to_features
from ..common.pp_utils import feature_to_substance


__all__ = ["RoadBoundaryExtractor", "setup_rb_extractor"]


def setup_rb_extractor(config: DictConfig) -> DefaultExtractor:
    model_loader = DefaultModelLoader(config, load_eff_rsrb_model)
    return RoadBoundaryExtractor(config, model_loader)


def load_eff_rsrb_model(
    model_path: str, config: DictConfig,
) -> torch.jit.ScriptModule:
    device = config.device if config is not None else "cuda:0"
    if device != "cpu" and not torch.cuda.is_available():
        device = "cpu"
    model = torch.jit.load(model_path)
    model.to(device)
    model.device = device
    return model


class RoadBoundaryExtractor(DefaultExtractor):
    def customized_inference(
        self, msg: DefaultExtractingMessage
    ) -> DefaultExtractingMessage:

        model = self.model_loader[0]
        device = model.device
        image = msg.input_data["ois"]
        image = np.expand_dims(image.transpose(2, 0, 1), axis=0)
        image = torch.from_numpy(image).to(device)
        vpd = msg.input_data.get("vpd_rb", None)
        if vpd is None:
            vpd = msg.input_data.get("vpd", None)
        vpd = torch.from_numpy(np.expand_dims(vpd, axis=0)).to(device).float()
        start_time = time.time()
        with torch.no_grad():
            pred = model(image, vpd)
        pred = pred.softmax(dim=1)[0].cpu().numpy()
        inference_time = time.time() - start_time

        msg.surface_segmap = (pred[2] > 0.1).astype(np.uint8)
        msg.boundary_segmap = (pred[1] > 0.1).astype(np.uint8)
        msg.inference_time = inference_time

        # Crop to original size of having input expanding
        if msg.tile_expand_width > 0:
            w = msg.tile_expand_width
            msg.surface_segmap = msg.surface_segmap[w:-w, w:-w]
            msg.boundary_segmap = msg.boundary_segmap[w:-w, w:-w]

        return msg

    def customized_post_processing(
        self, msg: DefaultExtractingMessage
    ) -> List:
        """post processing"""
        rb_pred = msg.boundary_segmap * 255  # unit8
        link_list = rb_mask_to_features(rb_pred)
        substances = feature_to_substance(
            msg.tileid, self.C.feature_class, link_list
        )
        return substances

    def customized_save_inference(
        self, substances: List, msg: DefaultExtractingMessage
    ) -> DefaultFileMapper:
        mapper = DefaultFileMapper(msg.tileid, self.C.local_output_dir)

        out_s3_bucket = msg.feature_output_bucket
        out_s3_key = msg.feature_output_prefix
        if out_s3_bucket is None:
            out_s3_bucket = self.C.aws.aws_s3_bucket
        if out_s3_key is None:
            out_s3_key = self.C.aws.aws_s3_pred_prefix

        if substances:
            if self.C.keep_local_copy:
                demo_image = msg.input_data["image"].copy()  # demo image
                if msg.tile_expand_width > 0:
                    w = msg.tile_expand_width
                    demo_image = demo_image[w:-w, w:-w, :]

                visualizer = Visualizer(demo_image)
                vis_image = visualizer.draw_substances(substances)
                vis_image.save(
                    mapper.append(
                        self.C.viz_suffix, DefaultFileMapper.DEBUG_RESULTS
                    )
                )
            feature_local_path = mapper.append(
                self.C.feature_suffix, DefaultFileMapper.REAL_RESULTS
            )
            GeojsonSaver(substances).save_geojson(feature_local_path)
            if Path(feature_local_path).is_file():
                if out_s3_key is not None:
                    uploadkey = os.path.join(
                        out_s3_key,
                        Path(feature_local_path).name,
                    )
                    s3_upload_file(
                        out_s3_bucket, feature_local_path, uploadkey
                    )
                if not self.C.keep_local_copy:
                    os.remove(feature_local_path)

        # segmap rb
        surface_file = mapper.append(
            self.C.surface_segmap_suffix, DefaultFileMapper.DEBUG_RESULTS
        )
        cv2.imwrite(surface_file, msg.surface_segmap * 255)
        if Path(surface_file).is_file():
            if out_s3_key is not None:
                uploadkey = os.path.join(out_s3_key, Path(surface_file).name)
                s3_upload_file(
                    out_s3_bucket, surface_file, uploadkey
                )
            if not self.C.keep_local_copy:
                os.remove(surface_file)

        if self.C.keep_local_copy:
            # segmap rs
            cv2.imwrite(
                mapper.append(
                    self.C.boundary_segmap_suffix,
                    DefaultFileMapper.DEBUG_RESULTS,
                ),
                msg.boundary_segmap * 255,
            )

            # input data
            im_demo = msg.input_data["image"].copy()  # demo image
            vpd = msg.input_data.get("vpd_rb", None)
            if vpd is None:
                vpd = msg.input_data.get("vpd", None)

            im_demo[vpd[0] > 0] = (0, 255, 0)
            im_demo[vpd[1] > 0] = (0, 255, 255)
            im_demo[vpd[2] > 0] = (255, 255, 0)
            cv2.imwrite(
                mapper.append(
                    self.C.input_demo_suffix, DefaultFileMapper.DEBUG_RESULTS
                ),
                im_demo,
            )

        # execution summary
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
