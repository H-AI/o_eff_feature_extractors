import json
from pathlib import Path


def load_engine_metadata(engine: Path) -> dict:
    metadata_path = engine.with_suffix(".metadata.json")
    if not metadata_path.exists():
        return {}
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_engine_request(
    engine: Path,
    engine_metadata: dict,
    image_size: int,
) -> None:
    if not engine.exists():
        raise FileNotFoundError(f"TensorRT engine not found: {engine}")
    supported_sizes = engine_metadata.get("supported_image_sizes")
    if supported_sizes:
        supported = {int(size) for size in supported_sizes}
        if int(image_size) not in supported:
            raise ValueError(
                "TensorRT engine does not support --image-size: "
                f"supported_image_sizes={sorted(supported)}, "
                f"requested_image_size={image_size}."
            )
    else:
        metadata_image_size = engine_metadata.get("image_size")
        if metadata_image_size is not None and int(metadata_image_size) != int(
            image_size
        ):
            raise ValueError(
                "TensorRT engine image size does not match --image-size: "
                f"engine_image_size={metadata_image_size}, "
                f"requested_image_size={image_size}."
            )
    precision = engine_metadata.get("precision_notes", {})
    if (
        precision
        and precision.get("engine_outputs") != "native_decoder_logits"
    ):
        raise ValueError(
            "TensorRT engine is not marked as native decoder logits. "
            "Rebuild it with product/lm_semseg/deploy/build_trt_engine.py."
        )
