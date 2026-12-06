"""EFF Extractor Docker Runner -- Formal Deployment."""
import os
from typing import Dict

from omegaconf import DictConfig, OmegaConf, ListConfig

from extractor_engine.engine import EffFeatureExecutor
from extractors import eff_extractor_registry, eff_dataloader_registry


def setup_dataloader(data_config: DictConfig):
    """Setup the local dataloader for the feature extraction job."""
    return eff_dataloader_registry[data_config.dataloader_name](data_config)


def setup_eff_extractors(job_config: DictConfig) -> Dict:
    engines = {}
    fname = job_config.feature_name
    if isinstance(fname, list | ListConfig):
        for f in fname:
            fcfg = OmegaConf.merge(job_config.extractor[f], job_config.data)
            engines[f] = eff_extractor_registry[f](fcfg)
    elif isinstance(fname, str):
        fcfg = OmegaConf.merge(job_config.extractor, job_config.data)
        engines[fname] = eff_extractor_registry[fname](fcfg)
    return engines


def main() -> None:

    EFF_ENV = os.getenv("EFF_ENV")
    FEATURE_MODE = os.getenv("FEATURE_MODE")
    assert EFF_ENV, "EFF_ENV must be set and non-empty"
    assert FEATURE_MODE, "FEATURE_MODE must be set and non-empty"

    # EFF configuration
    if FEATURE_MODE == "rb":
        config_file = "eff_rb_job_01.yaml"
    elif "lm" in FEATURE_MODE:
        config_file = "eff_rb_lm_job_01.yaml"
    else:
        raise ValueError(f"Unknown FEATURE_MODE: {FEATURE_MODE}")
    job_config = OmegaConf.load(config_file)

    # setup dataloader
    data_loader = setup_dataloader(job_config.data)

    # setup extractors
    extractors = setup_eff_extractors(job_config)

    # setup executor
    exec_cfg = OmegaConf.merge(job_config.executor, job_config.data)
    executor = EffFeatureExecutor(exec_cfg, data_loader, extractors)
    executor.load_models()
    executor.run()


if __name__ == "__main__":
    main()
