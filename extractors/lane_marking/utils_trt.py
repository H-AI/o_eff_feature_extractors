"""TensorRT runtime wrapper for the eff lm_semseg engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .eff_lane_model import LaneModelSpec
from ._bev_encoder import HeightStratumVPDRasterizer


def upsample_logits_to_image(
    logits: Mapping[str, torch.Tensor],
    image_hw: Sequence[int],
    align_corners: bool,
) -> Dict[str, torch.Tensor]:
    size = tuple(image_hw)
    return {
        "geo": F.interpolate(
            logits["geo"].float(),
            size=size,
            mode="bilinear",
            align_corners=align_corners,
        ).float(),
        "color": F.interpolate(
            logits["color"].float(),
            size=size,
            mode="bilinear",
            align_corners=align_corners,
        ).float(),
    }


def _load_engine_metadata(engine_path: Path) -> dict:
    metadata_path = engine_path.with_suffix(".metadata.json")
    if not metadata_path.exists():
        raise RuntimeError(
            "Missing TensorRT engine metadata. Expected "
            f"{metadata_path}. Rebuild the engine with build_trt_engine.py."
        )
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _validate_engine_metadata(metadata: dict, engine_path: Path) -> None:
    precision = metadata.get("precision_notes", {})
    if precision.get("engine_outputs") != "native_decoder_logits":
        raise RuntimeError(
            "TensorRT engine is not marked as native decoder logits: "
            f"engine={engine_path}, "
            f"engine_outputs={precision.get('engine_outputs')!r}. Rebuild "
            "from the current Step 3 ONNX export."
        )
    outside = set(precision.get("postprocess_outside_engine", []))
    if "fp32_bilinear_upsample" not in outside:
        raise RuntimeError(
            "TensorRT engine metadata does not keep final FP32 bilinear "
            f"upsample outside the engine: engine={engine_path}."
        )


def _require_trt():
    try:
        import tensorrt as trt
    except ImportError:
        raise SystemExit(
            "tensorrt is required for TensorRT inference."
        ) from None
    return trt


def _require_cudart():
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        raise SystemExit(
            "cuda-python is required for TensorRT inference."
        ) from None
    return cudart


def _check_cuda(error, message: str) -> None:
    cudart = _require_cudart()
    if error != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{message}: {error}")


def _malloc(nbytes: int) -> int:
    cudart = _require_cudart()
    error, ptr = cudart.cudaMalloc(nbytes)
    _check_cuda(error, "cudaMalloc failed")
    return int(ptr)


def _free(ptr: int) -> None:
    if ptr:
        cudart = _require_cudart()
        (error,) = cudart.cudaFree(ptr)
        _check_cuda(error, "cudaFree failed")


def _copy_host_to_device(ptr: int, array: np.ndarray) -> None:
    cudart = _require_cudart()
    contiguous = np.ascontiguousarray(array)
    (error,) = cudart.cudaMemcpy(
        ptr,
        contiguous.ctypes.data,
        contiguous.nbytes,
        cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
    )
    _check_cuda(error, "cudaMemcpy host-to-device failed")


def _copy_device_to_host(array: np.ndarray, ptr: int) -> None:
    cudart = _require_cudart()
    (error,) = cudart.cudaMemcpy(
        array.ctypes.data,
        ptr,
        array.nbytes,
        cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
    )
    _check_cuda(error, "cudaMemcpy device-to-host failed")


def _torch_dtype(trt, dtype) -> torch.dtype:
    np_dtype = trt.nptype(dtype)
    if np_dtype == np.float32:
        return torch.float32
    if np_dtype == np.float16:
        return torch.float16
    if np_dtype == np.int32:
        return torch.int32
    if np_dtype == np.int64:
        return torch.int64
    raise TypeError(f"Unsupported TensorRT output dtype: {dtype}")


class TensorRTLogitsEngine:
    """Run a TensorRT engine that consumes images/raster and returns logits."""

    def __init__(self, engine_path: Path, device: torch.device) -> None:
        if device.type != "cuda":
            raise ValueError("TensorRT inference requires a CUDA device.")
        torch.cuda.set_device(device)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.metadata = _load_engine_metadata(engine_path)
        _validate_engine_metadata(self.metadata, engine_path)
        trt = _require_trt()
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if engine is None:
            raise RuntimeError(f"Failed to deserialize engine: {engine_path}")
        self.trt = trt
        self.runtime = runtime
        self.engine = engine
        self.context = engine.create_execution_context()
        self.current_profile_index: int | None = None
        self.profile_by_image_size = self._profile_map_from_metadata()
        self.device_allocations: dict[str, tuple[int, int]] = {}
        self.input_names: list[str] = []
        self.output_names: list[str] = []
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            mode = engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
        self._validate_contract()

    def _profile_map_from_metadata(self) -> dict[int, int]:
        profiles = self.metadata.get("profiles") or []
        profile_map: dict[int, int] = {}
        for profile in profiles:
            image_size = profile.get("image_size")
            index = profile.get("index")
            if image_size is None or index is None:
                continue
            profile_map[int(image_size)] = int(index)
        image_size = self.metadata.get("image_size")
        if image_size is not None and not profile_map:
            profile_map[int(image_size)] = 0
        return profile_map

    def _validate_contract(self) -> None:
        expected_inputs = {"images", "vpd_raster"}
        expected_outputs = {"geo_logits", "color_logits"}
        inputs = set(self.input_names)
        outputs = set(self.output_names)
        if inputs != expected_inputs or outputs != expected_outputs:
            raise RuntimeError(
                "TensorRT engine IO contract mismatch. "
                f"inputs={sorted(inputs)}, expected={sorted(expected_inputs)}; "
                f"outputs={sorted(outputs)}, expected={sorted(expected_outputs)}"
            )

    def close(self) -> None:
        torch.cuda.set_device(self.device)
        self._clear_allocations()

    def _clear_allocations(self) -> None:
        for ptr, _ in self.device_allocations.values():
            _free(ptr)
        self.device_allocations.clear()

    def _profile_index_for_inputs(
        self,
        images_shape,
        vpd_raster_shape,
    ) -> int:
        batch = int(images_shape[0])
        image_h = int(images_shape[2])
        image_w = int(images_shape[3])
        raster_h = int(vpd_raster_shape[2])
        raster_w = int(vpd_raster_shape[3])
        if batch != 1:
            raise ValueError(
                "TensorRT lm_semseg engine supports batch size 1 only; "
                f"got images shape={tuple(images_shape)}."
            )
        if image_h != image_w:
            raise ValueError(
                "TensorRT lm_semseg engine expects square image inputs; "
                f"got images shape={tuple(images_shape)}."
            )
        if raster_h != raster_w or raster_h != image_h // 4:
            raise ValueError(
                "TensorRT lm_semseg VPD raster shape is incompatible with "
                "image shape: "
                f"images={tuple(images_shape)}, "
                f"vpd_raster={tuple(vpd_raster_shape)}."
            )
        if not self.profile_by_image_size:
            return 0
        profile_index = self.profile_by_image_size.get(image_h)
        if profile_index is None:
            supported = sorted(self.profile_by_image_size)
            raise ValueError(
                "TensorRT engine does not support requested image size: "
                f"image_size={image_h}, supported={supported}."
            )
        return profile_index

    def _set_profile_sync(self, profile_index: int) -> None:
        if self.current_profile_index == profile_index:
            return
        if not self.context.set_optimization_profile_async(profile_index, 0):
            raise RuntimeError(
                "Failed to set TensorRT optimization profile "
                f"{profile_index}."
            )
        self.current_profile_index = profile_index
        self._clear_allocations()

    def _set_profile_torch(
        self,
        profile_index: int,
        stream: torch.cuda.Stream,
    ) -> None:
        if self.current_profile_index == profile_index:
            return
        if not self.context.set_optimization_profile_async(
            profile_index,
            int(stream.cuda_stream),
        ):
            raise RuntimeError(
                "Failed to set TensorRT optimization profile "
                f"{profile_index}."
            )
        self.current_profile_index = profile_index
        self._clear_allocations()

    def _ensure_allocation(self, name: str, nbytes: int) -> int:
        current = self.device_allocations.get(name)
        if current is not None and current[1] >= nbytes:
            return current[0]
        if current is not None:
            _free(current[0])
        ptr = _malloc(nbytes)
        self.device_allocations[name] = (ptr, nbytes)
        return ptr

    def run(
        self,
        images: np.ndarray,
        vpd_raster: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        torch.cuda.set_device(self.device)
        inputs = {
            "images": np.ascontiguousarray(
                images.astype(np.float32, copy=False)
            ),
            "vpd_raster": np.ascontiguousarray(
                vpd_raster.astype(np.float32, copy=False)
            ),
        }
        profile_index = self._profile_index_for_inputs(
            inputs["images"].shape,
            inputs["vpd_raster"].shape,
        )
        self._set_profile_sync(profile_index)
        for name, array in inputs.items():
            if not self.context.set_input_shape(name, tuple(array.shape)):
                raise RuntimeError(f"Failed to set TensorRT shape for {name}")
            ptr = self._ensure_allocation(name, array.nbytes)
            _copy_host_to_device(ptr, array)
            self.context.set_tensor_address(name, ptr)

        outputs: Dict[str, np.ndarray] = {}
        for name in self.output_names:
            shape = tuple(
                int(dim) for dim in self.context.get_tensor_shape(name)
            )
            dtype = self.trt.nptype(self.engine.get_tensor_dtype(name))
            array = np.empty(shape, dtype=dtype)
            ptr = self._ensure_allocation(name, array.nbytes)
            self.context.set_tensor_address(name, ptr)
            outputs[name] = array

        if not self.context.execute_async_v3(0):
            raise RuntimeError("TensorRT execute_async_v3 failed.")

        for name, array in outputs.items():
            ptr, _ = self.device_allocations[name]
            _copy_device_to_host(array, ptr)
        # No keep_alive is needed here: TensorRT addresses refer to persistent
        # device buffers owned by self.device_allocations.
        return outputs

    def run_torch(
        self,
        images: torch.Tensor,
        vpd_raster: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        torch.cuda.set_device(self.device)
        if not images.is_cuda or not vpd_raster.is_cuda:
            raise ValueError("run_torch expects CUDA tensors.")
        if images.device != self.device or vpd_raster.device != self.device:
            raise ValueError(
                "run_torch tensor device mismatch: "
                f"engine_device={self.device}, images={images.device}, "
                f"vpd_raster={vpd_raster.device}"
            )
        inputs = {
            "images": images.detach().contiguous().float(),
            "vpd_raster": vpd_raster.detach().contiguous().float(),
        }
        stream = torch.cuda.current_stream(images.device)
        profile_index = self._profile_index_for_inputs(
            inputs["images"].shape,
            inputs["vpd_raster"].shape,
        )
        self._set_profile_torch(profile_index, stream)
        for name, tensor in inputs.items():
            if not self.context.set_input_shape(name, tuple(tensor.shape)):
                raise RuntimeError(f"Failed to set TensorRT shape for {name}")
            self.context.set_tensor_address(name, int(tensor.data_ptr()))

        outputs: Dict[str, torch.Tensor] = {}
        for name in self.output_names:
            shape = tuple(
                int(dim) for dim in self.context.get_tensor_shape(name)
            )
            dtype = _torch_dtype(self.trt, self.engine.get_tensor_dtype(name))
            tensor = torch.empty(shape, device=images.device, dtype=dtype)
            self.context.set_tensor_address(name, int(tensor.data_ptr()))
            outputs[name] = tensor

        # TensorRT uses raw tensor addresses until the stream completes.
        # Keep temporaries alive if contiguous/float conversions allocated.
        keep_alive = list(inputs.values()) + list(outputs.values())
        if not self.context.execute_async_v3(int(stream.cuda_stream)):
            raise RuntimeError("TensorRT execute_async_v3 failed.")
        stream.synchronize()
        del keep_alive
        return outputs


class TensorRTRasterPostprocessModel(nn.Module):

    align_corners = False

    def __init__(self, spec: LaneModelSpec) -> None:
        super().__init__()
        if spec.vpd_encoder.type != "BEVHeightStratumEncoder":
            raise ValueError(
                f"Unsupported VPD encoder: {spec.vpd_encoder.type!r}"
            )
        self.spec = spec
        self.vpd_encoder = HeightStratumVPDRasterizer(
            img_hw=spec.vpd_encoder.img_hw,
            base_stride=spec.vpd_encoder.base_stride,
            num_point_classes=spec.vpd_encoder.num_point_classes,
            num_strata=spec.vpd_encoder.num_strata,
            stratum_centers=spec.vpd_encoder.stratum_centers,
            stratum_widths=spec.vpd_encoder.stratum_widths,
            z_ref_percentile=spec.vpd_encoder.z_ref_percentile,
            z_dz_max=spec.vpd_encoder.z_dz_max,
        )

    def rasterize_vpd_strata(
        self,
        vpd_pc_points: torch.Tensor,
    ) -> torch.Tensor:
        return self.vpd_encoder.rasterize_vpd_strata(vpd_pc_points)


def _validate_native_logit_shapes(
    outputs: Dict[str, torch.Tensor],
    image_hw: tuple[int, int],
) -> None:
    for name, tensor in outputs.items():
        output_hw = tuple(int(v) for v in tensor.shape[-2:])
        if output_hw == image_hw:
            raise RuntimeError(
                "TensorRT engine returned full-resolution logits for "
                f"{name}: output_hw={output_hw}, image_hw={image_hw}. "
                "This looks like a stale pre-native-logit engine with final "
                "upsample inside TensorRT. Rebuild the engine."
            )
        if output_hw[0] > image_hw[0] or output_hw[1] > image_hw[1]:
            raise RuntimeError(
                "TensorRT engine returned logits larger than the input image "
                f"for {name}: output_hw={output_hw}, image_hw={image_hw}."
            )


class TensorRTProductInference:

    def __init__(
        self,
        engine_path: Path,
        product_model: torch.nn.Module,
        device: torch.device,
    ) -> None:
        if device.type != "cuda":
            raise ValueError("TensorRT inference requires a CUDA device.")
        torch.cuda.set_device(device)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.engine = TensorRTLogitsEngine(engine_path, self.device)
        self.product_model = product_model

    def close(self) -> None:
        self.engine.close()

    def logits(
        self,
        images: torch.Tensor,
        vpd_pc_points: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        vpd_raster = self.product_model.rasterize_vpd_strata(vpd_pc_points)
        return self.logits_from_raster(images, vpd_raster)

    def logits_from_raster(
        self,
        images: torch.Tensor,
        vpd_raster: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        native_logits = self.native_logits_from_raster(images, vpd_raster)
        return upsample_logits_to_image(
            native_logits,
            images.shape[2:],
            self.product_model.align_corners,
        )

    def native_logits_from_raster(
        self,
        images: torch.Tensor,
        vpd_raster: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.engine.run_torch(images, vpd_raster)
        native_logits = {
            "geo": outputs["geo_logits"].float(),
            "color": outputs["color_logits"].float(),
        }
        _validate_native_logit_shapes(
            native_logits,
            tuple(int(v) for v in images.shape[2:]),
        )
        return native_logits

    def logits_from_raster_numpy(
        self,
        images: np.ndarray,
        vpd_raster: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        native_logits = self.native_logits_from_raster_numpy(
            images,
            vpd_raster,
        )
        return upsample_logits_to_image(
            native_logits,
            images.shape[2:],
            self.product_model.align_corners,
        )

    def native_logits_from_raster_numpy(
        self,
        images: np.ndarray,
        vpd_raster: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.engine.run(images, vpd_raster)
        native_logits = {
            "geo": torch.from_numpy(outputs["geo_logits"])
            .to(self.device)
            .float(),
            "color": torch.from_numpy(outputs["color_logits"])
            .to(self.device)
            .float(),
        }
        _validate_native_logit_shapes(
            native_logits,
            tuple(int(v) for v in images.shape[2:]),
        )
        return native_logits

    def predict(
        self,
        images: torch.Tensor,
        vpd_pc_points: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        logits = self.logits(images, vpd_pc_points)
        return {
            "geo": torch.softmax(logits["geo"], dim=1),
            "color": torch.softmax(logits["color"], dim=1),
        }
