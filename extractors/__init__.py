from .road_boundary import setup_rb_extractor, setup_rb_dataloader
from .lane_marking import setup_lm_extractor, setup_lm_dataloader


eff_extractor_registry = {
    "eff_road_boundary": setup_rb_extractor,
    "eff_lane_marking": setup_lm_extractor,
}

eff_dataloader_registry = {
    "eff_road_boundary": setup_rb_dataloader,
    "eff_lane_marking": setup_lm_dataloader,
}


__all__ = [
    # "setup_rb_extractor",
    # "setup_lm_extractor",
    "eff_extractor_registry",
    "eff_dataloader_registry",
]
